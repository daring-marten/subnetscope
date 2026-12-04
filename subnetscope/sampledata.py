"""Seeded synthetic metagraph snapshots for offline demos and tests.

IMPORTANT: everything produced here is SAMPLE data. It is generated
locally with a fixed random seed, is labeled ``source="sample"`` on
every snapshot, and must never be presented as live chain state. It
exists so the simulator, anomaly detectors and dashboard can be
exercised end-to-end without network access.

The generator builds a realistic subnet: a handful of high-stake
validators, a long tail of miners with Zipf-like quality, honest
validators scoring miners by quality + noise — plus three planted
anomalies the detectors are expected to find:

* a weight-copying validator pair (one copies the other's weights),
* a validator that goes silent (stale ``last_update``, frozen weights),
* a miner whose incentive jumps sharply between epochs.
"""

from __future__ import annotations

import hashlib
import random

from .snapshot import Neuron, Snapshot
from .yuma import YumaParams, run_epoch

SAMPLE_NETUID = 1
SAMPLE_TEMPO = 360
START_BLOCK = 9_600_000


def _fake_ss58(seed_text: str) -> str:
    """Deterministic fake ss58-looking address (sample data only)."""
    digest = hashlib.sha256(seed_text.encode()).digest()
    alphabet = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
    body = "".join(alphabet[b % len(alphabet)] for b in digest[:44])
    return "5" + body


def generate_history(
    netuid: int = SAMPLE_NETUID,
    n_validators: int = 8,
    n_miners: int = 24,
    epochs: int = 6,
    seed: int = 20261203,
    plant_anomalies: bool = True,
) -> list[Snapshot]:
    """Generate ``epochs`` consecutive snapshots of one sample subnet."""
    rng = random.Random(seed)

    # Miner quality: Zipf-like long tail.
    quality = [1.0 / (i + 1) ** 0.8 for i in range(n_miners)]
    rng.shuffle(quality)
    # Validator stakes: a few whales, then a tail.
    stakes = sorted(
        (rng.uniform(2_000, 60_000) for _ in range(n_validators)), reverse=True
    )

    params = YumaParams(kappa=0.5, bonds_moving_average=0.9, bonds_penalty=0.1)
    bonds: list[list[float]] | None = None
    history: list[Snapshot] = []

    copier_idx = n_validators - 1  # last validator copies validator 0
    silent_idx = n_validators - 2  # second-to-last goes silent after epoch 2
    jumper_uid = 3  # miner whose quality spikes in the final epoch

    frozen_weights: dict[int, float] = {}
    for epoch in range(epochs):
        block = START_BLOCK + epoch * SAMPLE_TEMPO
        eff_quality = list(quality)
        if plant_anomalies and epoch == epochs - 1:
            eff_quality[jumper_uid] = max(eff_quality) * 3.0

        weight_rows: list[list[float]] = []
        for vi in range(n_validators):
            if plant_anomalies and vi == silent_idx and epoch >= 2 and frozen_weights:
                row = [frozen_weights.get(j, 0.0) for j in range(n_miners)]
                weight_rows.append(row)
                continue
            row = [
                max(0.0, q * rng.uniform(0.7, 1.3)) for q in eff_quality
            ]
            weight_rows.append(row)
        if plant_anomalies and epoch >= 1:
            # Copier mirrors validator 0 exactly (with tiny jitter pre-plant).
            weight_rows[copier_idx] = list(weight_rows[0])
        if epoch == 1:
            frozen_weights = {
                j: w for j, w in enumerate(weight_rows[silent_idx])
            }

        result = run_epoch(
            stakes, weight_rows, params, bonds=bonds, emission=100.0
        )
        bonds = result.bonds

        neurons: list[Neuron] = []
        for vi in range(n_validators):
            last_update = block
            if plant_anomalies and vi == silent_idx and epoch >= 2:
                last_update = START_BLOCK + SAMPLE_TEMPO  # frozen at epoch 1
            neurons.append(
                Neuron(
                    uid=vi,
                    hotkey=_fake_ss58(f"val-{netuid}-{vi}"),
                    coldkey=_fake_ss58(f"cold-val-{netuid}-{vi}"),
                    stake=stakes[vi],
                    dividends=result.dividends[vi],
                    emission=result.validator_emission[vi],
                    validator=True,
                    active=True,
                    last_update=last_update,
                    weights={
                        n_validators + j: w
                        for j, w in enumerate(result.clipped_weights[vi])
                    },
                )
            )
        for mi in range(n_miners):
            uid = n_validators + mi
            neurons.append(
                Neuron(
                    uid=uid,
                    hotkey=_fake_ss58(f"miner-{netuid}-{mi}"),
                    coldkey=_fake_ss58(f"cold-miner-{netuid}-{mi}"),
                    stake=rng.uniform(10, 500),
                    incentive=result.incentive[mi],
                    trust=result.trust[mi],
                    consensus=result.consensus[mi],
                    rank=result.rank[mi],
                    emission=result.miner_emission[mi],
                    validator=False,
                    active=True,
                    last_update=block,
                )
            )

        history.append(
            Snapshot(
                netuid=netuid,
                block=block,
                tempo=SAMPLE_TEMPO,
                kappa=params.kappa,
                bonds_moving_average=params.bonds_moving_average,
                bonds_penalty=params.bonds_penalty,
                subnet_emission=100.0,
                neurons=neurons,
                source="sample",
                captured_at=f"sample-epoch-{epoch}",
            )
        )
    return history


def sample_subnet_list() -> list[dict]:
    """A small sample subnet registry (used when live registry is unreachable)."""
    names = [
        (0, "root", "Root network"),
        (1, "apex", "Text prompting"),
        (3, "templar", "Pre-training"),
        (8, "taoshi", "Time-series prediction"),
        (19, "nineteen", "Inference"),
        (64, "chutes", "Serverless compute"),
    ]
    rng = random.Random(7)
    return [
        {
            "netuid": netuid,
            "name": name,
            "description": desc,
            "neurons": rng.randint(64, 256),
            "emission_share": round(rng.uniform(0.2, 4.0), 3),
            "health": "sample",
            "source": "sample",
        }
        for netuid, name, desc in names
    ]
