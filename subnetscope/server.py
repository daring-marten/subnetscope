"""Local dashboard server (stdlib http.server).

Serves the single-file dashboard plus a small JSON API:

  GET  /                      dashboard (dashboard/index.html)
  GET  /api/status            live chain status        [live-rpc]
  GET  /api/subnets           subnet registry          [live-metagraphed]
  GET  /api/subnet/<netuid>   live hyperparams+health  [live-rpc]
  GET  /api/sample            bundled sample history   [sample]
  GET  /api/anomalies         alerts on sample history [sample]
  POST /api/simulate          run Yuma sim on sample snapshot [sample]

Every payload carries a ``source`` field so the dashboard can label
provenance honestly. Live calls are cached briefly to stay polite to
the public endpoints.
"""

from __future__ import annotations

import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from .anomalies import run_all
from .chain import ChainError, Metagraphed, SubtensorRPC
from .sampledata import generate_history, sample_subnet_list
from .snapshot import load_history
from .yuma import YumaParams, cabal_capture, gini, simulate, sweep_parameter

ROOT = Path(__file__).resolve().parent.parent
DASHBOARD = ROOT / "dashboard" / "index.html"
SAMPLE_PATH = ROOT / "data" / "sample_history.json"

_cache: dict[str, tuple[float, object]] = {}
_CACHE_TTL = 30.0


def _cached(key: str, fn):
    now = time.time()
    if key in _cache and now - _cache[key][0] < _CACHE_TTL:
        return _cache[key][1]
    value = fn()
    _cache[key] = (now, value)
    return value


def _sample_history():
    if SAMPLE_PATH.exists():
        return load_history(SAMPLE_PATH)
    return generate_history()


def _status_payload() -> dict:
    try:
        return _cached("status", lambda: SubtensorRPC().status())
    except ChainError as exc:
        return {"source": "unavailable", "error": str(exc)}


def _subnets_payload() -> dict:
    try:
        rows = _cached("subnets", lambda: Metagraphed().subnets())
        return {"source": "live-metagraphed", "subnets": rows}
    except ChainError:
        return {"source": "sample", "subnets": sample_subnet_list()}


def _subnet_payload(netuid: int) -> dict:
    rpc = SubtensorRPC()
    out: dict = {"netuid": netuid, "source": "live-rpc"}
    try:
        out["block"] = rpc.block_number()
        out["tempo"] = rpc.subnet_tempo(netuid)
        out["kappa"] = rpc.subnet_kappa(netuid)
        out["bonds_moving_average"] = rpc.subnet_bonds_moving_average(netuid)
    except ChainError as exc:
        out["error"] = str(exc)
    try:
        out["health"] = Metagraphed().subnet_health(netuid)
    except ChainError:
        out["health"] = None
    return out


def _simulate_payload(body: dict) -> dict:
    history = _sample_history()
    snap = history[-1]
    stakes, weights, val_uids, miner_uids = snap.weight_matrix()
    params = YumaParams(
        kappa=float(body.get("kappa", 0.5)),
        kappa_high=float(body.get("kappa_high", 1.0)),
        bonds_moving_average=float(body.get("bonds_moving_average", 0.9)),
        bonds_penalty=float(body.get("bonds_penalty", 0.0)),
        miner_emission_ratio=float(body.get("miner_emission_ratio", 0.5)),
    )
    epochs = int(body.get("epochs", 20))
    sim = simulate(stakes, weights, params, epochs=epochs, emission_per_epoch=100.0)
    totals = sim.total_miner_emission()
    pool = sum(totals) or 1.0
    # Per-epoch incentive share of the top miner, for the trajectory chart.
    top_idx = max(range(len(totals)), key=lambda j: totals[j]) if totals else 0
    trajectory = [
        {"epoch": e + 1, "top_miner_share": round(ep.incentive[top_idx], 6),
         "gini": round(gini(ep.incentive), 6)}
        for e, ep in enumerate(sim.epochs)
    ]
    payload = {
        "source": snap.source,
        "netuid": snap.netuid,
        "block": snap.block,
        "params": {
            "kappa": params.kappa,
            "kappa_high": params.kappa_high,
            "bonds_moving_average": params.bonds_moving_average,
            "bonds_penalty": params.bonds_penalty,
            "miner_emission_ratio": params.miner_emission_ratio,
            "epochs": epochs,
        },
        "miners": [
            {"uid": miner_uids[j], "emission": round(totals[j], 2),
             "share": round(totals[j] / pool, 6)}
            for j in range(len(miner_uids))
        ],
        "validators": [
            {"uid": val_uids[i], "emission": round(v, 2),
             "trust": round(sim.final.validator_trust[i], 4)}
            for i, v in enumerate(sim.total_validator_emission())
        ],
        "trajectory": trajectory,
        "incentive_gini": round(gini(totals), 6),
    }
    cabal_vals = body.get("cabal_validators") or []
    cabal_mins = body.get("cabal_miners") or []
    if cabal_vals and cabal_mins:
        val_index = {uid: i for i, uid in enumerate(val_uids)}
        min_index = {uid: j for j, uid in enumerate(miner_uids)}
        payload["cabal"] = cabal_capture(
            stakes, weights,
            [val_index[int(u)] for u in cabal_vals],
            [min_index[int(u)] for u in cabal_mins],
            params, epochs=epochs,
        )
    sweep_param = body.get("sweep")
    if sweep_param:
        values = [float(v) for v in body.get("sweep_values", [0.3, 0.5, 0.7, 0.9])]
        payload["sweep"] = [
            {k: v for k, v in s.items()
             if k not in ("miner_emission", "validator_emission")}
            for s in sweep_parameter(stakes, weights, params, sweep_param,
                                     values, epochs=epochs)
        ]
    return payload


class Handler(BaseHTTPRequestHandler):
    server_version = "SubnetScope/0.1"

    def log_message(self, fmt, *args):  # keep the console quiet
        pass

    def _send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802 (stdlib naming)
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            if not DASHBOARD.exists():
                self._send_json({"error": "dashboard not found"}, 404)
                return
            body = DASHBOARD.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif path == "/api/status":
            self._send_json(_status_payload())
        elif path == "/api/subnets":
            self._send_json(_subnets_payload())
        elif path.startswith("/api/subnet/"):
            try:
                netuid = int(path.rsplit("/", 1)[1])
            except ValueError:
                self._send_json({"error": "bad netuid"}, 400)
                return
            self._send_json(_subnet_payload(netuid))
        elif path == "/api/sample":
            history = _sample_history()
            self._send_json({
                "source": "sample",
                "snapshots": [s.to_dict() for s in history],
            })
        elif path == "/api/anomalies":
            alerts = run_all(_sample_history())
            self._send_json({
                "source": "sample",
                "alerts": [a.to_dict() for a in alerts],
            })
        else:
            self._send_json({"error": "not found"}, 404)

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path != "/api/simulate":
            self._send_json({"error": "not found"}, 404)
            return
        length = int(self.headers.get("Content-Length", 0))
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
            self._send_json(_simulate_payload(body))
        except (ValueError, KeyError) as exc:
            self._send_json({"error": str(exc)}, 400)


def serve(host: str = "127.0.0.1", port: int = 8787) -> None:
    server = ThreadingHTTPServer((host, port), Handler)
    print(f"SubnetScope dashboard: http://{host}:{port}/  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()
