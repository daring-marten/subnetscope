"""Live chain-data clients (stdlib only, keyless by default).

Three layered sources, each labeled so the UI never confuses them:

1. **Subtensor JSON-RPC** (public OnFinality endpoint, no key):
   block height, node health, and scalar hyperparameter storage reads
   (Tempo, Kappa, BondsMovingAverage, TotalNetworks) via
   ``state_getStorage`` with locally constructed Substrate storage keys.
2. **metagraphed REST** (https://api.metagraph.sh, no key): subnet
   registry + health probes.
3. **taostats** (optional): full metagraph fetch when the user provides
   ``TAOSTATS_API_KEY`` (free tier). Off by default.

If every live source is unreachable, callers fall back to the bundled
sample snapshots — always labeled as sample data.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import urllib.error
import urllib.request

DEFAULT_RPC_URL = "https://bittensor-finney.api.onfinality.io/public"
METAGRAPHED_URL = "https://api.metagraph.sh"
TAOSTATS_URL = "https://api.taostats.io"
USER_AGENT = "subnetscope/0.1 (+https://github.com/daring-marten/subnetscope)"


class ChainError(RuntimeError):
    pass


def _http_json(url: str, payload: dict | None = None, headers: dict | None = None,
               timeout: float = 20.0) -> dict:
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, method="POST" if data else "GET")
    req.add_header("User-Agent", USER_AGENT)
    req.add_header("Accept", "application/json")
    if data:
        req.add_header("Content-Type", "application/json")
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode())
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise ChainError(f"{url}: {exc}") from exc


# --------------------------------------------------------------------------
# xxhash64 (pure Python) + Substrate storage keys
# --------------------------------------------------------------------------

_MASK64 = (1 << 64) - 1
_P1, _P2, _P3, _P4, _P5 = (
    11400714785074694791,
    14029467366897019727,
    1609587929392839161,
    9650029242287828579,
    2870177450012600261,
)


def _rotl(x: int, r: int) -> int:
    return ((x << r) | (x >> (64 - r))) & _MASK64


def _round(acc: int, val: int) -> int:
    acc = (acc + val * _P2) & _MASK64
    acc = _rotl(acc, 31)
    return (acc * _P1) & _MASK64


def xxh64(data: bytes, seed: int = 0) -> int:
    """xxHash64 of ``data`` (reference algorithm, pure Python)."""
    n = len(data)
    p = 0
    if n >= 32:
        v1 = (seed + _P1 + _P2) & _MASK64
        v2 = (seed + _P2) & _MASK64
        v3 = seed & _MASK64
        v4 = (seed - _P1) & _MASK64
        limit = n - 32
        while p <= limit:
            v1 = _round(v1, struct.unpack_from("<Q", data, p)[0])
            v2 = _round(v2, struct.unpack_from("<Q", data, p + 8)[0])
            v3 = _round(v3, struct.unpack_from("<Q", data, p + 16)[0])
            v4 = _round(v4, struct.unpack_from("<Q", data, p + 24)[0])
            p += 32
        h = (_rotl(v1, 1) + _rotl(v2, 7) + _rotl(v3, 12) + _rotl(v4, 18)) & _MASK64
        for v in (v1, v2, v3, v4):
            v = _round(0, v)
            h ^= v
            h = (h * _P1 + _P4) & _MASK64
    else:
        h = (seed + _P5) & _MASK64
    h = (h + n) & _MASK64
    while p + 8 <= n:
        k = _round(0, struct.unpack_from("<Q", data, p)[0])
        h ^= k
        h = (_rotl(h, 27) * _P1 + _P4) & _MASK64
        p += 8
    if p + 4 <= n:
        h ^= (struct.unpack_from("<I", data, p)[0] * _P1) & _MASK64
        h = (_rotl(h, 23) * _P2 + _P3) & _MASK64
        p += 4
    while p < n:
        h ^= (data[p] * _P5) & _MASK64
        h = _rotl(h, 11) * _P1 & _MASK64
        p += 1
    h ^= h >> 33
    h = h * _P2 & _MASK64
    h ^= h >> 29
    h = h * _P3 & _MASK64
    h ^= h >> 32
    return h


def twox128(data: bytes) -> bytes:
    """Substrate twox128 hash: xxh64(seed 0) ++ xxh64(seed 1), little-endian."""
    return struct.pack("<Q", xxh64(data, 0)) + struct.pack("<Q", xxh64(data, 1))


def blake2_128_concat(key: bytes) -> bytes:
    """Substrate Blake2_128Concat hasher: blake2b-128(key) ++ key."""
    return hashlib.blake2b(key, digest_size=16).digest() + key


def storage_key(pallet: str, item: str, map_key: bytes | None = None,
                hasher: str = "blake2_128_concat") -> str:
    """Hex storage key for a value (map_key=None) or a map entry.

    ``hasher`` is ``"blake2_128_concat"`` (default) or ``"identity"``
    (key bytes appended raw — used by SubtensorModule's per-netuid maps).
    """
    key = twox128(pallet.encode()) + twox128(item.encode())
    if map_key is not None:
        if hasher == "identity":
            key += map_key
        elif hasher == "blake2_128_concat":
            key += blake2_128_concat(map_key)
        else:
            raise ValueError(f"unknown hasher: {hasher}")
    return "0x" + key.hex()


def netuid_key(netuid: int) -> bytes:
    """SCALE encoding of a NetUid (u16) map key."""
    return struct.pack("<H", netuid)


# --------------------------------------------------------------------------
# Subtensor RPC client
# --------------------------------------------------------------------------


class SubtensorRPC:
    def __init__(self, url: str = DEFAULT_RPC_URL, timeout: float = 20.0):
        self.url = url
        self.timeout = timeout
        self._id = 0

    def call(self, method: str, params: list | None = None):
        self._id += 1
        body = _http_json(
            self.url,
            {"jsonrpc": "2.0", "id": self._id, "method": method, "params": params or []},
            timeout=self.timeout,
        )
        if "error" in body:
            raise ChainError(f"{method}: {body['error']}")
        return body.get("result")

    def block_number(self) -> int:
        header = self.call("chain_getHeader", [])
        return int(header["number"], 16)

    def health(self) -> dict:
        return self.call("system_health", [])

    def chain_name(self) -> str:
        return self.call("system_chain", [])

    def get_storage(self, key_hex: str) -> bytes | None:
        result = self.call("state_getStorage", [key_hex])
        if result is None:
            return None
        return bytes.fromhex(result[2:])

    def total_networks(self) -> int | None:
        raw = self.get_storage(storage_key("SubtensorModule", "TotalNetworks"))
        return struct.unpack("<H", raw[:2])[0] if raw and len(raw) >= 2 else None

    def subnet_tempo(self, netuid: int) -> int | None:
        raw = self.get_storage(
            storage_key("SubtensorModule", "Tempo", netuid_key(netuid),
                        hasher="identity")
        )
        return struct.unpack("<H", raw[:2])[0] if raw and len(raw) >= 2 else None

    def subnet_kappa(self, netuid: int) -> float | None:
        """Kappa is stored as u16; the float value is raw / 65535."""
        raw = self.get_storage(
            storage_key("SubtensorModule", "Kappa", netuid_key(netuid),
                        hasher="identity")
        )
        if raw and len(raw) >= 2:
            return struct.unpack("<H", raw[:2])[0] / 65535
        return None

    def subnet_bonds_moving_average(self, netuid: int) -> float | None:
        """BondsMovingAverage is stored as u64 fixed-point (raw / 1_000_000)."""
        raw = self.get_storage(
            storage_key("SubtensorModule", "BondsMovingAverage",
                        netuid_key(netuid), hasher="identity")
        )
        if raw and len(raw) >= 8:
            return struct.unpack("<Q", raw[:8])[0] / 1_000_000
        return None

    def status(self) -> dict:
        return {
            "source": "live-rpc",
            "endpoint": self.url,
            "chain": self.chain_name(),
            "block": self.block_number(),
            "health": self.health(),
            "total_networks": self.total_networks(),
        }


# --------------------------------------------------------------------------
# metagraphed registry client (keyless)
# --------------------------------------------------------------------------


class Metagraphed:
    def __init__(self, base_url: str = METAGRAPHED_URL, timeout: float = 20.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def subnets(self) -> list[dict]:
        body = _http_json(f"{self.base_url}/api/v1/subnets", timeout=self.timeout)
        data = body.get("data", {})
        out = []
        for sn in data.get("subnets", []):
            identity = sn.get("identity") or {}
            out.append(
                {
                    "netuid": sn.get("netuid"),
                    "name": sn.get("name") or identity.get("subnet_name") or "",
                    "description": sn.get("description") or identity.get("description") or "",
                    "neurons": sn.get("participant_count") or sn.get("neuron_count"),
                    "emission_share": sn.get("emission_share"),
                    "lifecycle": sn.get("lifecycle"),
                    "mechanisms": sn.get("mechanism_count"),
                    "integration_readiness": sn.get("integration_readiness"),
                    "health": (sn.get("health") or {}).get("status")
                    if isinstance(sn.get("health"), dict)
                    else sn.get("health"),
                    "source": "live-metagraphed",
                }
            )
        return out

    def subnet_health(self, netuid: int) -> dict:
        body = _http_json(
            f"{self.base_url}/api/v1/subnets/{netuid}/health", timeout=self.timeout
        )
        return body.get("data", {})


# --------------------------------------------------------------------------
# taostats (optional, needs a free API key)
# --------------------------------------------------------------------------


class Taostats:
    """Optional full-metagraph source. Requires TAOSTATS_API_KEY."""

    def __init__(self, api_key: str | None = None, base_url: str = TAOSTATS_URL,
                 timeout: float = 30.0):
        self.api_key = api_key or os.environ.get("TAOSTATS_API_KEY", "")
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def metagraph(self, netuid: int, limit: int = 512) -> dict:
        if not self.available:
            raise ChainError("TAOSTATS_API_KEY not set")
        return _http_json(
            f"{self.base_url}/api/metagraph/latest/v1?netuid={netuid}&limit={limit}",
            headers={"Authorization": self.api_key},
            timeout=self.timeout,
        )
