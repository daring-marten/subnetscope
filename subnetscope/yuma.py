"""Yuma Consensus simulator core.

A faithful, dependency-free re-implementation of the Yuma Consensus
epoch math used by the Subtensor pallet (``pallets/subtensor/src/epoch``),
following the specification in the Bittensor docs
(https://www.bittensor.com/docs/internals/consensus):

1.  Each validator's weight row is normalized to sum to 1.
2.  ``prerank_j = sum_i S_i * W_ij`` (stake-weighted sum of raw weights).
3.  ``consensus_j`` is the maximum weight on miner ``j`` supported by at
    least a ``kappa`` fraction of total active stake (stake-weighted
    median; kappa defaults to 0.5 on-chain, stored as 32767/65535).
4.  Weights are clipped: ``W'_ij = min(W_ij, kappa_high * consensus_j)``.
5.  ``rank_j = sum_i S_i * W'_ij`` and ``trust_j = rank_j / prerank_j``.
6.  Bonds move toward clipped weights with a moving average
    (``bonds_moving_average`` = alpha), and validators whose weights were
    clipped are penalized by ``bonds_penalty`` (beta).
7.  ``incentive_j ~ sum_i S_i * B_ij`` (normalized) pays miners.
8.  ``dividends_i ~ sum_j B_ij * incentive_j`` (normalized) pays validators.
9.  Epoch emission is split between miners and validators by
    ``miner_emission_ratio``; the subnet owner cut (18% on-chain) is
    applied by the caller when presenting totals.

Everything is plain ``list[float]`` math so the simulator runs anywhere
Python 3.10+ runs, with no third-party packages.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

# On-chain defaults (SubtensorModule hyperparameters).
DEFAULT_KAPPA = 32767 / 65535  # ~0.5
DEFAULT_KAPPA_HIGH = 1.0
DEFAULT_BONDS_MOVING_AVERAGE = 900_000 / 1_000_000  # alpha stored as u64 / 1e6
DEFAULT_BONDS_PENALTY = 0.0
DEFAULT_TEMPO = 360  # blocks per epoch
OWNER_CUT = 0.18


@dataclass(frozen=True)
class YumaParams:
    """Hyperparameters of one Yuma epoch run."""

    kappa: float = DEFAULT_KAPPA
    kappa_high: float = DEFAULT_KAPPA_HIGH
    bonds_moving_average: float = DEFAULT_BONDS_MOVING_AVERAGE
    bonds_penalty: float = DEFAULT_BONDS_PENALTY
    miner_emission_ratio: float = 0.5

    def validate(self) -> None:
        if not 0.0 < self.kappa <= 1.0:
            raise ValueError(f"kappa must be in (0, 1], got {self.kappa}")
        if self.kappa_high <= 0:
            raise ValueError(f"kappa_high must be > 0, got {self.kappa_high}")
        if not 0.0 <= self.bonds_moving_average <= 1.0:
            raise ValueError(
                f"bonds_moving_average must be in [0, 1], got {self.bonds_moving_average}"
            )
        if not 0.0 <= self.bonds_penalty <= 1.0:
            raise ValueError(f"bonds_penalty must be in [0, 1], got {self.bonds_penalty}")
        if not 0.0 <= self.miner_emission_ratio <= 1.0:
            raise ValueError(
                f"miner_emission_ratio must be in [0, 1], got {self.miner_emission_ratio}"
            )


@dataclass
class EpochResult:
    """Outputs of a single Yuma epoch."""

    prerank: list[float]
    consensus: list[float]
    rank: list[float]
    trust: list[float]
    validator_trust: list[float]
    clipped_weights: list[list[float]]
    bonds: list[list[float]]
    incentive: list[float]
    dividends: list[float]
    miner_emission: list[float]
    validator_emission: list[float]
    emission_total: float


def _normalize(values: list[float]) -> list[float]:
    total = sum(values)
    if total <= 0:
        return [0.0] * len(values)
    return [v / total for v in values]


def normalize_rows(weights: list[list[float]]) -> list[list[float]]:
    """Normalize each validator's weight row to sum to 1 (zero rows stay zero)."""
    return [_normalize(list(row)) for row in weights]


def stake_weighted_consensus(
    weights_col: list[float], stakes: list[float], kappa: float
) -> float:
    """Maximum weight supported by at least ``kappa`` of total stake.

    Validators are ordered by their weight on the miner, highest first.
    Walking down that order while accumulating stake, the consensus is the
    weight at which cumulative stake first reaches ``kappa`` of the total:
    at least ``kappa`` of stake backs a weight at least that high.
    """
    total_stake = sum(stakes)
    if total_stake <= 0:
        return 0.0
    pairs = sorted(zip(weights_col, stakes), key=lambda p: p[0], reverse=True)
    threshold = kappa * total_stake
    cumulative = 0.0
    for weight, stake in pairs:
        cumulative += stake
        if cumulative >= threshold:
            return weight
    return pairs[-1][0] if pairs else 0.0


def run_epoch(
    stakes: list[float],
    weights: list[list[float]],
    params: YumaParams,
    bonds: list[list[float]] | None = None,
    emission: float = 1.0,
) -> EpochResult:
    """Run one Yuma epoch.

    ``stakes[i]`` is validator i's stake (any unit; normalized internally).
    ``weights[i][j]`` is validator i's weight on miner j (rows normalized).
    ``bonds`` carries over from the previous epoch; ``None`` starts at zero.
    ``emission`` is the total TAO/alpha emitted this epoch (before the
    subnet-owner cut, which callers apply separately).
    """
    params.validate()
    n_val = len(stakes)
    if n_val == 0:
        raise ValueError("at least one validator is required")
    if len(weights) != n_val:
        raise ValueError("weights must have one row per validator")
    n_min = len(weights[0])
    if any(len(row) != n_min for row in weights):
        raise ValueError("all weight rows must have the same length")

    stake = _normalize(list(stakes))
    w = normalize_rows(weights)
    if bonds is None:
        bonds = [[0.0] * n_min for _ in range(n_val)]

    # Prerank: stake-weighted sum of raw weights.
    prerank = [
        sum(stake[i] * w[i][j] for i in range(n_val)) for j in range(n_min)
    ]

    # Consensus per miner, then clip.
    consensus = [
        stake_weighted_consensus([w[i][j] for i in range(n_val)], stake, params.kappa)
        for j in range(n_min)
    ]
    clipped = [
        [min(w[i][j], params.kappa_high * consensus[j]) for j in range(n_min)]
        for i in range(n_val)
    ]

    # Rank and trust.
    rank = [
        sum(stake[i] * clipped[i][j] for i in range(n_val)) for j in range(n_min)
    ]
    trust = [
        (rank[j] / prerank[j]) if prerank[j] > 0 else 0.0 for j in range(n_min)
    ]
    # Validator trust: fraction of the validator's weight that survived clipping.
    validator_trust = []
    for i in range(n_val):
        raw_sum = sum(w[i])
        kept = sum(clipped[i])
        validator_trust.append((kept / raw_sum) if raw_sum > 0 else 0.0)

    # Bonds: moving average toward clipped weights; clipped validators are
    # penalized proportionally to how much of their weight was clipped.
    alpha = params.bonds_moving_average
    beta = params.bonds_penalty
    new_bonds: list[list[float]] = []
    for i in range(n_val):
        clipped_fraction = 1.0 - validator_trust[i]
        penalty_factor = 1.0 - beta * clipped_fraction
        row = []
        for j in range(n_min):
            moved = (1.0 - alpha) * bonds[i][j] + alpha * clipped[i][j]
            row.append(max(0.0, moved * penalty_factor))
        new_bonds.append(row)

    # Incentive (miners) and dividends (validators).
    incentive_raw = [
        sum(stake[i] * new_bonds[i][j] for i in range(n_val)) for j in range(n_min)
    ]
    incentive = _normalize(incentive_raw)
    dividends_raw = [
        sum(new_bonds[i][j] * incentive[j] for j in range(n_min)) for i in range(n_val)
    ]
    dividends = _normalize(dividends_raw)

    miner_pool = emission * params.miner_emission_ratio
    validator_pool = emission * (1.0 - params.miner_emission_ratio)
    miner_emission = [miner_pool * v for v in incentive]
    validator_emission = [validator_pool * v for v in dividends]

    return EpochResult(
        prerank=prerank,
        consensus=consensus,
        rank=rank,
        trust=trust,
        validator_trust=validator_trust,
        clipped_weights=clipped,
        bonds=new_bonds,
        incentive=incentive,
        dividends=dividends,
        miner_emission=miner_emission,
        validator_emission=validator_emission,
        emission_total=emission,
    )


@dataclass
class SimulationResult:
    """Outputs of a multi-epoch simulation."""

    params: YumaParams
    epochs: list[EpochResult] = field(default_factory=list)

    @property
    def final(self) -> EpochResult:
        return self.epochs[-1]

    def total_miner_emission(self) -> list[float]:
        if not self.epochs:
            return []
        n = len(self.epochs[0].miner_emission)
        return [
            sum(ep.miner_emission[j] for ep in self.epochs) for j in range(n)
        ]

    def total_validator_emission(self) -> list[float]:
        if not self.epochs:
            return []
        n = len(self.epochs[0].validator_emission)
        return [
            sum(ep.validator_emission[i] for ep in self.epochs) for i in range(n)
        ]


def simulate(
    stakes: list[float],
    weights: list[list[float]],
    params: YumaParams,
    epochs: int = 20,
    emission_per_epoch: float = 1.0,
    weight_schedule: list[list[list[float]]] | None = None,
) -> SimulationResult:
    """Run ``epochs`` consecutive Yuma epochs, carrying bonds forward.

    ``weight_schedule`` optionally supplies a fresh weight matrix per epoch
    (e.g. to model validators changing their scores over time); otherwise
    the same weights are reused every epoch.
    """
    if epochs < 1:
        raise ValueError("epochs must be >= 1")
    result = SimulationResult(params=params)
    bonds: list[list[float]] | None = None
    for e in range(epochs):
        w = weight_schedule[e] if weight_schedule else weights
        ep = run_epoch(stakes, w, params, bonds=bonds, emission=emission_per_epoch)
        result.epochs.append(ep)
        bonds = ep.bonds
    return result


def gini(values: list[float]) -> float:
    """Gini coefficient of a distribution (0 = perfectly equal, 1 = maximal)."""
    vals = sorted(v for v in values if v >= 0)
    n = len(vals)
    total = sum(vals)
    if n == 0 or total <= 0:
        return 0.0
    cumulative = sum((i + 1) * v for i, v in enumerate(vals))
    return (2.0 * cumulative) / (n * total) - (n + 1) / n


def cabal_capture(
    stakes: list[float],
    honest_weights: list[list[float]],
    cabal_validators: list[int],
    cabal_miners: list[int],
    params: YumaParams,
    epochs: int = 20,
) -> dict:
    """Measure how much miner emission a colluding cabal can capture.

    Honest validators keep ``honest_weights``. Cabal validators instead put
    all of their weight on ``cabal_miners``. Returns the share of total
    miner emission captured by cabal miners, versus the share those same
    miners would earn if everyone voted honestly — the "capture premium"
    that Yuma's clipping is designed to keep near zero for minority cabals.
    """
    n_min = len(honest_weights[0])
    cabal_weights = [list(row) for row in honest_weights]
    for i in cabal_validators:
        row = [0.0] * n_min
        share = 1.0 / len(cabal_miners) if cabal_miners else 0.0
        for j in cabal_miners:
            row[j] = share
        cabal_weights[i] = row

    honest_sim = simulate(stakes, honest_weights, params, epochs=epochs)
    cabal_sim = simulate(stakes, cabal_weights, params, epochs=epochs)

    honest_totals = honest_sim.total_miner_emission()
    cabal_totals = cabal_sim.total_miner_emission()
    honest_pool = sum(honest_totals) or 1.0
    cabal_pool = sum(cabal_totals) or 1.0
    honest_share = sum(honest_totals[j] for j in cabal_miners) / honest_pool
    cabal_share = sum(cabal_totals[j] for j in cabal_miners) / cabal_pool
    cabal_stake = sum(stakes[i] for i in cabal_validators) / (sum(stakes) or 1.0)
    return {
        "cabal_stake_share": cabal_stake,
        "honest_share": honest_share,
        "cabal_share": cabal_share,
        "capture_premium": cabal_share - honest_share,
        "epochs": epochs,
    }


def sweep_parameter(
    stakes: list[float],
    weights: list[list[float]],
    base: YumaParams,
    parameter: str,
    values: list[float],
    epochs: int = 20,
) -> list[dict]:
    """Run the simulation once per value of one parameter; summarize outcomes.

    Each summary reports the incentive Gini (concentration), the top miner's
    emission share, mean miner trust, and mean validator trust — the numbers
    a subnet owner needs to compare parameter choices.
    """
    summaries = []
    for value in values:
        kwargs = {
            "kappa": base.kappa,
            "kappa_high": base.kappa_high,
            "bonds_moving_average": base.bonds_moving_average,
            "bonds_penalty": base.bonds_penalty,
            "miner_emission_ratio": base.miner_emission_ratio,
        }
        if parameter not in kwargs:
            raise ValueError(f"unknown parameter: {parameter}")
        kwargs[parameter] = value
        params = YumaParams(**kwargs)
        sim = simulate(stakes, weights, params, epochs=epochs)
        totals = sim.total_miner_emission()
        pool = sum(totals) or 1.0
        final = sim.final
        summaries.append(
            {
                "parameter": parameter,
                "value": value,
                "incentive_gini": gini(totals),
                "top_miner_share": (max(totals) / pool) if totals else 0.0,
                "mean_trust": (sum(final.trust) / len(final.trust)) if final.trust else 0.0,
                "mean_validator_trust": (
                    sum(final.validator_trust) / len(final.validator_trust)
                )
                if final.validator_trust
                else 0.0,
                "miner_emission": totals,
                "validator_emission": sim.total_validator_emission(),
            }
        )
    return summaries


def math_is_finite(values: list[float]) -> bool:
    return all(math.isfinite(v) for v in values)
