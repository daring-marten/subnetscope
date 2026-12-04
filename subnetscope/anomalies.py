"""Consensus-anomaly detectors over metagraph snapshot history.

Three detector families, matching what subnet owners and validators
actually watch for:

* **Weight copying** — a validator that mirrors another validator's
  weight vector instead of scoring miners itself. Detected with
  pairwise Pearson correlation (and exact-match ratio) between
  validator weight rows in the latest snapshot.
* **Rank / incentive shifts** — miners whose incentive share moves by
  more than a threshold between consecutive snapshots (sudden quality
  changes, or a validator cabal starting/stopping support).
* **Validator downtime** — validators whose weights are frozen across
  snapshots or whose ``last_update`` is stale relative to the subnet
  tempo, plus validators that stopped setting weights entirely.

Every alert carries the evidence numbers so a human can judge it;
detectors never mutate the snapshots.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .snapshot import Snapshot
from .yuma import gini


@dataclass
class Alert:
    kind: str  # "weight_copying" | "rank_shift" | "validator_downtime" | "concentration"
    severity: str  # "info" | "warning" | "critical"
    netuid: int
    block: int
    subject: str  # human-readable subject (uids involved)
    detail: str
    evidence: dict

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "severity": self.severity,
            "netuid": self.netuid,
            "block": self.block,
            "subject": self.subject,
            "detail": self.detail,
            "evidence": self.evidence,
        }


def _pearson(a: list[float], b: list[float]) -> float:
    n = len(a)
    if n == 0 or n != len(b):
        return 0.0
    mean_a = sum(a) / n
    mean_b = sum(b) / n
    num = sum((x - mean_a) * (y - mean_b) for x, y in zip(a, b))
    den_a = math.sqrt(sum((x - mean_a) ** 2 for x in a))
    den_b = math.sqrt(sum((y - mean_b) ** 2 for y in b))
    if den_a == 0 or den_b == 0:
        return 1.0 if a == b else 0.0
    return num / (den_a * den_b)


def detect_weight_copying(
    snapshot: Snapshot,
    correlation_threshold: float = 0.98,
    exact_ratio_threshold: float = 0.95,
) -> list[Alert]:
    """Flag validator pairs whose weight vectors are near-identical."""
    alerts: list[Alert] = []
    vals = [v for v in snapshot.validators() if v.weights]
    miner_uids = sorted({uid for v in vals for uid in v.weights})
    if len(vals) < 2 or not miner_uids:
        return alerts
    rows = {v.uid: [v.weights.get(u, 0.0) for u in miner_uids] for v in vals}
    uids = sorted(rows)
    for x in range(len(uids)):
        for y in range(x + 1, len(uids)):
            a, b = rows[uids[x]], rows[uids[y]]
            corr = _pearson(a, b)
            exact = sum(1 for p, q in zip(a, b) if abs(p - q) < 1e-12) / len(a)
            if corr >= correlation_threshold and exact >= exact_ratio_threshold:
                alerts.append(
                    Alert(
                        kind="weight_copying",
                        severity="critical" if exact >= 0.999 else "warning",
                        netuid=snapshot.netuid,
                        block=snapshot.block,
                        subject=f"validators {uids[x]} & {uids[y]}",
                        detail=(
                            f"Weight vectors are {exact:.1%} identical "
                            f"(Pearson r={corr:.4f}); one validator appears to "
                            "copy the other's scores instead of evaluating miners."
                        ),
                        evidence={
                            "validator_a": uids[x],
                            "validator_b": uids[y],
                            "pearson": round(corr, 6),
                            "exact_match_ratio": round(exact, 6),
                            "miners_compared": len(miner_uids),
                        },
                    )
                )
    return alerts


def detect_rank_shifts(
    history: list[Snapshot], shift_threshold: float = 0.05
) -> list[Alert]:
    """Flag miners whose incentive share jumps between consecutive snapshots."""
    alerts: list[Alert] = []
    for prev, cur in zip(history, history[1:]):
        prev_inc = {n.uid: n.incentive for n in prev.miners()}
        for miner in cur.miners():
            before = prev_inc.get(miner.uid)
            if before is None:
                continue
            delta = miner.incentive - before
            if abs(delta) >= shift_threshold:
                alerts.append(
                    Alert(
                        kind="rank_shift",
                        severity="warning" if abs(delta) < 0.15 else "critical",
                        netuid=cur.netuid,
                        block=cur.block,
                        subject=f"miner {miner.uid}",
                        detail=(
                            f"Incentive share moved {before:.2%} -> "
                            f"{miner.incentive:.2%} ({delta:+.2%}) between "
                            f"blocks {prev.block} and {cur.block}."
                        ),
                        evidence={
                            "miner_uid": miner.uid,
                            "before": round(before, 6),
                            "after": round(miner.incentive, 6),
                            "delta": round(delta, 6),
                            "from_block": prev.block,
                            "to_block": cur.block,
                        },
                    )
                )
    return alerts


def detect_validator_downtime(
    history: list[Snapshot], stale_tempos: int = 2
) -> list[Alert]:
    """Flag validators with frozen weights or stale ``last_update``."""
    alerts: list[Alert] = []
    if not history:
        return alerts
    latest = history[-1]
    tempo = latest.tempo or 360
    for val in latest.validators():
        age_blocks = latest.block - val.last_update
        if val.last_update and age_blocks > stale_tempos * tempo:
            alerts.append(
                Alert(
                    kind="validator_downtime",
                    severity="critical",
                    netuid=latest.netuid,
                    block=latest.block,
                    subject=f"validator {val.uid}",
                    detail=(
                        f"last_update is {age_blocks} blocks old "
                        f"({age_blocks / tempo:.1f} tempos); the validator "
                        "has stopped setting weights."
                    ),
                    evidence={
                        "validator_uid": val.uid,
                        "last_update": val.last_update,
                        "age_blocks": age_blocks,
                        "tempo": tempo,
                    },
                )
            )
            continue
        if not val.weights:
            alerts.append(
                Alert(
                    kind="validator_downtime",
                    severity="warning",
                    netuid=latest.netuid,
                    block=latest.block,
                    subject=f"validator {val.uid}",
                    detail="Validator has stake but set no weights in the latest snapshot.",
                    evidence={"validator_uid": val.uid, "stake": val.stake},
                )
            )
            continue
        # Frozen weights across the last two snapshots.
        if len(history) >= 2:
            prev_val = next(
                (v for v in history[-2].validators() if v.uid == val.uid), None
            )
            if prev_val and prev_val.weights == val.weights and val.weights:
                alerts.append(
                    Alert(
                        kind="validator_downtime",
                        severity="warning",
                        netuid=latest.netuid,
                        block=latest.block,
                        subject=f"validator {val.uid}",
                        detail=(
                            "Weight vector is byte-identical to the previous "
                            "snapshot; the validator may be offline or "
                            "replaying stale scores."
                        ),
                        evidence={
                            "validator_uid": val.uid,
                            "weights_unchanged": True,
                            "from_block": history[-2].block,
                            "to_block": latest.block,
                        },
                    )
                )
    return alerts


def detect_concentration(
    snapshot: Snapshot, gini_threshold: float = 0.85
) -> list[Alert]:
    """Flag extreme incentive concentration (few miners taking everything)."""
    incentives = [m.incentive for m in snapshot.miners()]
    if not incentives:
        return []
    g = gini(incentives)
    if g < gini_threshold:
        return []
    top = max(snapshot.miners(), key=lambda m: m.incentive)
    return [
        Alert(
            kind="concentration",
            severity="warning",
            netuid=snapshot.netuid,
            block=snapshot.block,
            subject=f"subnet {snapshot.netuid}",
            detail=(
                f"Incentive Gini is {g:.3f}; top miner {top.uid} holds "
                f"{top.incentive:.1%} of miner incentive."
            ),
            evidence={
                "gini": round(g, 6),
                "top_miner_uid": top.uid,
                "top_miner_share": round(top.incentive, 6),
                "miners": len(incentives),
            },
        )
    ]


def run_all(history: list[Snapshot]) -> list[Alert]:
    """Run every detector over a snapshot history (oldest first)."""
    if not history:
        return []
    alerts: list[Alert] = []
    alerts += detect_weight_copying(history[-1])
    alerts += detect_rank_shifts(history)
    alerts += detect_validator_downtime(history)
    alerts += detect_concentration(history[-1])
    order = {"critical": 0, "warning": 1, "info": 2}
    alerts.sort(key=lambda a: (order.get(a.severity, 3), -a.block))
    return alerts
