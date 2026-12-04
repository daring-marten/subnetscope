"""SubnetScope command-line interface.

Commands:
  status                 live chain status (Subtensor RPC, keyless)
  subnets                subnet registry (metagraphed, keyless)
  watch <netuid>         live hyperparams + health for one subnet
  simulate               run the Yuma simulator on a snapshot
  anomalies              run consensus-anomaly detectors
  snapshot generate      write bundled sample snapshot history (SAMPLE data)
  serve                  start the local dashboard + JSON API
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .anomalies import run_all
from .chain import ChainError, Metagraphed, SubtensorRPC
from .sampledata import generate_history, sample_subnet_list
from .snapshot import load_history, save_history
from .yuma import YumaParams, cabal_capture, simulate, sweep_parameter

DEFAULT_SAMPLE_PATH = Path(__file__).resolve().parent.parent / "data" / "sample_history.json"


def _load_history(args) -> list:
    path = Path(args.snapshot) if getattr(args, "snapshot", None) else DEFAULT_SAMPLE_PATH
    if path.exists():
        return load_history(path)
    return generate_history()


def cmd_status(args) -> int:
    rpc = SubtensorRPC(url=args.rpc)
    try:
        status = rpc.status()
    except ChainError as exc:
        print(f"chain unreachable: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(status, indent=1))
    else:
        print(f"chain:          {status['chain']}  ({status['source']})")
        print(f"endpoint:       {status['endpoint']}")
        print(f"block:          {status['block']:,}")
        print(f"peers:          {status['health'].get('peers')}")
        print(f"syncing:        {status['health'].get('isSyncing')}")
        print(f"total networks: {status['total_networks']}")
    return 0


def cmd_subnets(args) -> int:
    rows = None
    if not args.sample:
        try:
            rows = Metagraphed().subnets()
        except ChainError as exc:
            print(f"metagraphed unreachable ({exc}); using sample registry",
                  file=sys.stderr)
    if rows is None:
        rows = sample_subnet_list()
    if args.json:
        print(json.dumps(rows, indent=1))
        return 0
    print(f"{'netuid':>6}  {'name':<28} {'neurons':>7}  {'life':<10} source")
    for r in rows[: args.limit]:
        print(
            f"{r['netuid']:>6}  {(r['name'] or '')[:28]:<28} "
            f"{r['neurons'] if r['neurons'] is not None else '-':>7}  "
            f"{(r.get('lifecycle') or '-'):<10} {r['source']}"
        )
    print(f"... {len(rows)} subnets total")
    return 0


def cmd_watch(args) -> int:
    rpc = SubtensorRPC(url=args.rpc)
    out: dict = {"netuid": args.netuid, "source": "live-rpc"}
    try:
        out["block"] = rpc.block_number()
        out["tempo"] = rpc.subnet_tempo(args.netuid)
        out["kappa"] = rpc.subnet_kappa(args.netuid)
        out["bonds_moving_average"] = rpc.subnet_bonds_moving_average(args.netuid)
    except ChainError as exc:
        print(f"chain unreachable: {exc}", file=sys.stderr)
        return 1
    try:
        out["health"] = Metagraphed().subnet_health(args.netuid)
    except ChainError:
        out["health"] = None
    if args.json:
        print(json.dumps(out, indent=1))
    else:
        print(f"netuid {args.netuid} @ block {out['block']:,} ({out['source']})")
        print(f"  tempo:                {out['tempo']}")
        print(f"  kappa:                {out['kappa']}")
        print(f"  bonds_moving_average: {out['bonds_moving_average']}")
        if out["health"]:
            print(f"  health:               {json.dumps(out['health'])[:200]}")
    return 0


def _params_from_args(args) -> YumaParams:
    return YumaParams(
        kappa=args.kappa,
        kappa_high=args.kappa_high,
        bonds_moving_average=args.bonds_moving_average,
        bonds_penalty=args.bonds_penalty,
        miner_emission_ratio=args.miner_ratio,
    )


def cmd_simulate(args) -> int:
    history = _load_history(args)
    snap = history[-1]
    stakes, weights, val_uids, miner_uids = snap.weight_matrix()
    params = _params_from_args(args)
    sim = simulate(stakes, weights, params, epochs=args.epochs,
                   emission_per_epoch=args.emission)
    totals = sim.total_miner_emission()
    pool = sum(totals) or 1.0
    report = {
        "source": snap.source,
        "netuid": snap.netuid,
        "block": snap.block,
        "params": {
            "kappa": params.kappa,
            "kappa_high": params.kappa_high,
            "bonds_moving_average": params.bonds_moving_average,
            "bonds_penalty": params.bonds_penalty,
            "miner_emission_ratio": params.miner_emission_ratio,
            "epochs": args.epochs,
            "emission_per_epoch": args.emission,
        },
        "miners": [
            {"uid": miner_uids[j], "emission": round(totals[j], 4),
             "share": round(totals[j] / pool, 6)}
            for j in range(len(miner_uids))
        ],
        "validators": [
            {"uid": val_uids[i], "emission": round(v, 4)}
            for i, v in enumerate(sim.total_validator_emission())
        ],
    }
    if args.cabal_validators:
        cabal_vals = [int(x) for x in args.cabal_validators.split(",")]
        cabal_mins = [int(x) for x in args.cabal_miners.split(",")]
        val_index = {uid: i for i, uid in enumerate(val_uids)}
        min_index = {uid: j for j, uid in enumerate(miner_uids)}
        report["cabal"] = cabal_capture(
            stakes, weights,
            [val_index[u] for u in cabal_vals],
            [min_index[u] for u in cabal_mins],
            params, epochs=args.epochs,
        )
    if args.sweep:
        values = [float(x) for x in args.sweep_values.split(",")]
        report["sweep"] = [
            {k: v for k, v in s.items() if k not in ("miner_emission", "validator_emission")}
            for s in sweep_parameter(stakes, weights, params, args.sweep, values,
                                     epochs=args.epochs)
        ]
    if args.json:
        print(json.dumps(report, indent=1))
        return 0
    print(f"Yuma simulation — subnet {snap.netuid} @ block {snap.block} "
          f"[{snap.source} data], {args.epochs} epochs")
    print(f"kappa={params.kappa} kappa_high={params.kappa_high} "
          f"alpha={params.bonds_moving_average} beta={params.bonds_penalty}")
    print(f"\n{'miner':>6} {'emission':>10} {'share':>8}")
    for m in sorted(report["miners"], key=lambda m: -m["emission"])[:15]:
        print(f"{m['uid']:>6} {m['emission']:>10.2f} {m['share']:>8.2%}")
    if "cabal" in report:
        c = report["cabal"]
        print(f"\ncabal stake share: {c['cabal_stake_share']:.1%}  "
              f"honest share: {c['honest_share']:.1%}  "
              f"cabal share: {c['cabal_share']:.1%}  "
              f"capture premium: {c['capture_premium']:+.1%}")
    if "sweep" in report:
        print(f"\nsweep {args.sweep}:")
        for s in report["sweep"]:
            print(f"  {s['value']:>6}  gini={s['incentive_gini']:.3f}  "
                  f"top={s['top_miner_share']:.1%}  "
                  f"trust={s['mean_trust']:.3f}  vtrust={s['mean_validator_trust']:.3f}")
    return 0


def cmd_anomalies(args) -> int:
    history = _load_history(args)
    alerts = run_all(history)
    if args.json:
        print(json.dumps([a.to_dict() for a in alerts], indent=1))
        return 0
    src = history[-1].source if history else "?"
    print(f"{len(alerts)} alert(s) on subnet {history[-1].netuid} [{src} data]")
    for a in alerts:
        print(f"[{a.severity.upper():>8}] {a.kind:<20} {a.subject} — {a.detail}")
    return 0


def cmd_snapshot_generate(args) -> int:
    history = generate_history(netuid=args.netuid, epochs=args.epochs)
    path = Path(args.out) if args.out else DEFAULT_SAMPLE_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    save_history(history, path)
    print(f"wrote {len(history)} SAMPLE snapshots to {path}")
    return 0


def cmd_serve(args) -> int:
    from .server import serve

    serve(host=args.host, port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="subnetscope",
                                description="Bittensor subnet health, Yuma simulation, anomaly alerts")
    p.add_argument("--version", action="version", version=f"subnetscope {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("status", help="live chain status")
    s.add_argument("--rpc", default="https://bittensor-finney.api.onfinality.io/public")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_status)

    s = sub.add_parser("subnets", help="subnet registry")
    s.add_argument("--sample", action="store_true", help="use sample registry")
    s.add_argument("--limit", type=int, default=20)
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_subnets)

    s = sub.add_parser("watch", help="live hyperparams for one subnet")
    s.add_argument("netuid", type=int)
    s.add_argument("--rpc", default="https://bittensor-finney.api.onfinality.io/public")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_watch)

    s = sub.add_parser("simulate", help="run the Yuma simulator")
    s.add_argument("--snapshot", help="snapshot history JSON (default: bundled sample)")
    s.add_argument("--kappa", type=float, default=0.5)
    s.add_argument("--kappa-high", type=float, default=1.0)
    s.add_argument("--bonds-moving-average", type=float, default=0.9)
    s.add_argument("--bonds-penalty", type=float, default=0.0)
    s.add_argument("--miner-ratio", type=float, default=0.5)
    s.add_argument("--epochs", type=int, default=20)
    s.add_argument("--emission", type=float, default=100.0)
    s.add_argument("--cabal-validators", help="comma-separated validator uids")
    s.add_argument("--cabal-miners", help="comma-separated miner uids")
    s.add_argument("--sweep", choices=["kappa", "kappa_high", "bonds_moving_average",
                                       "bonds_penalty", "miner_emission_ratio"])
    s.add_argument("--sweep-values", default="0.3,0.5,0.7,0.9")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_simulate)

    s = sub.add_parser("anomalies", help="run anomaly detectors")
    s.add_argument("--snapshot", help="snapshot history JSON (default: bundled sample)")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_anomalies)

    s = sub.add_parser("snapshot", help="snapshot tools")
    ss = s.add_subparsers(dest="subcommand", required=True)
    g = ss.add_parser("generate", help="generate SAMPLE snapshot history")
    g.add_argument("--netuid", type=int, default=1)
    g.add_argument("--epochs", type=int, default=6)
    g.add_argument("--out")
    g.set_defaults(fn=cmd_snapshot_generate)

    s = sub.add_parser("serve", help="start the dashboard server")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8787)
    s.set_defaults(fn=cmd_serve)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
