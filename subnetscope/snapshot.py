"""Metagraph snapshot model shared by the chain client, sample data,
simulator and anomaly detectors.

A *snapshot* is one subnet's metagraph at one block: every neuron's
stake, incentive, dividends, trust, consensus, rank and emission, plus
each validator's weight vector. Snapshots serialize to/from JSON so the
CLI, dashboard and tests all speak the same format.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Neuron:
    uid: int
    hotkey: str
    coldkey: str = ""
    stake: float = 0.0
    incentive: float = 0.0
    dividends: float = 0.0
    trust: float = 0.0
    consensus: float = 0.0
    rank: float = 0.0
    emission: float = 0.0
    validator: bool = False
    active: bool = True
    last_update: int = 0
    # validator weights: {miner_uid: weight}; empty for miners
    weights: dict[int, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["weights"] = {str(k): v for k, v in self.weights.items()}
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Neuron":
        d = dict(d)
        d["weights"] = {int(k): float(v) for k, v in d.get("weights", {}).items()}
        return cls(**d)


@dataclass
class Snapshot:
    netuid: int
    block: int
    tempo: int = 360
    kappa: float = 0.5
    bonds_moving_average: float = 0.9
    bonds_penalty: float = 0.0
    subnet_emission: float = 0.0
    neurons: list[Neuron] = field(default_factory=list)
    # Provenance label: "live-rpc", "live-metagraphed", "sample", "imported".
    source: str = "sample"
    captured_at: str = ""

    def validators(self) -> list[Neuron]:
        return [n for n in self.neurons if n.validator]

    def miners(self) -> list[Neuron]:
        return [n for n in self.neurons if not n.validator]

    def weight_matrix(self) -> tuple[list[float], list[list[float]], list[int], list[int]]:
        """Return (stakes, weights, validator_uids, miner_uids) for the simulator."""
        vals = self.validators()
        mins = self.miners()
        miner_uids = [m.uid for m in mins]
        stakes = [v.stake for v in vals]
        weights = [
            [v.weights.get(uid, 0.0) for uid in miner_uids] for v in vals
        ]
        return stakes, weights, [v.uid for v in vals], miner_uids

    def to_dict(self) -> dict:
        d = asdict(self)
        d["neurons"] = [n.to_dict() for n in self.neurons]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Snapshot":
        d = dict(d)
        d["neurons"] = [Neuron.from_dict(n) for n in d.get("neurons", [])]
        return cls(**d)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=1))

    @classmethod
    def load(cls, path: str | Path) -> "Snapshot":
        return cls.from_dict(json.loads(Path(path).read_text()))


def save_history(history: list[Snapshot], path: str | Path) -> None:
    Path(path).write_text(json.dumps([s.to_dict() for s in history], indent=1))


def load_history(path: str | Path) -> list[Snapshot]:
    return [Snapshot.from_dict(d) for d in json.loads(Path(path).read_text())]
