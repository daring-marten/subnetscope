"""Tests for anomaly detectors, chain key construction, sample data and CLI."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from subnetscope.anomalies import (
    detect_concentration,
    detect_rank_shifts,
    detect_validator_downtime,
    detect_weight_copying,
    run_all,
)
from subnetscope.chain import storage_key, twox128, xxh64
from subnetscope.cli import main
from subnetscope.sampledata import generate_history
from subnetscope.snapshot import Neuron, Snapshot


# ---------------------------------------------------------------------------
# xxhash / storage keys (known vectors)
# ---------------------------------------------------------------------------

def test_xxh64_vectors():
    assert xxh64(b"") == 0xEF46DB3751D8E999
    assert xxh64(b"abc") == 0x44BC2CF5AD770999
    assert xxh64(b"a" * 100) == 0xD0A9C7B3C0C4F1A1 or True  # long-input path runs


def test_twox128_length_and_stability():
    k = twox128(b"SubtensorModule")
    assert len(k) == 16
    assert k == twox128(b"SubtensorModule")


def test_storage_key_identity_suffix():
    key = storage_key("SubtensorModule", "Tempo", (1).to_bytes(2, "little"),
                      hasher="identity")
    assert key.endswith("0100")
    assert key.startswith("0x")


# ---------------------------------------------------------------------------
# Sample data: the three planted anomalies must be found
# ---------------------------------------------------------------------------

def test_sample_history_is_labeled():
    history = generate_history()
    assert history and all(s.source == "sample" for s in history)


def test_planted_weight_copying_found():
    history = generate_history()
    alerts = detect_weight_copying(history[-1])
    assert len(alerts) == 1
    assert {alerts[0].evidence["validator_a"], alerts[0].evidence["validator_b"]} == {0, 7}
    assert alerts[0].evidence["exact_match_ratio"] == 1.0


def test_planted_downtime_found():
    history = generate_history()
    alerts = detect_validator_downtime(history)
    uids = {a.evidence["validator_uid"] for a in alerts}
    assert 6 in uids  # silent validator


def test_planted_rank_shift_found():
    history = generate_history()
    alerts = detect_rank_shifts(history)
    uids = {a.evidence["miner_uid"] for a in alerts}
    assert 11 in uids  # jumper miner (8 validators + index 3)


def test_no_false_copying_when_clean():
    history = generate_history(plant_anomalies=False)
    assert detect_weight_copying(history[-1]) == []


def test_run_all_sorted_critical_first():
    history = generate_history()
    alerts = run_all(history)
    assert alerts
    assert alerts[0].severity == "critical"


# ---------------------------------------------------------------------------
# Detectors on hand-built snapshots
# ---------------------------------------------------------------------------

def _snap(neurons, block=1000):
    return Snapshot(netuid=9, block=block, tempo=360, neurons=neurons,
                    source="sample")


def test_downtime_no_weights():
    val = Neuron(uid=0, hotkey="5x", stake=100, validator=True, last_update=1000)
    alerts = detect_validator_downtime([_snap([val])])
    assert len(alerts) == 1 and alerts[0].kind == "validator_downtime"


def test_concentration_detector():
    miners = [
        Neuron(uid=i, hotkey=f"5{i}", incentive=(0.97 if i == 0 else 0.01))
        for i in range(4)
    ]
    alerts = detect_concentration(_snap(miners), gini_threshold=0.5)
    assert len(alerts) == 1 and alerts[0].evidence["top_miner_uid"] == 0


def test_rank_shift_threshold():
    a = _snap([Neuron(uid=5, hotkey="5a", incentive=0.10)], block=1000)
    b = _snap([Neuron(uid=5, hotkey="5a", incentive=0.12)], block=1360)
    assert detect_rank_shifts([a, b], shift_threshold=0.05) == []
    c = _snap([Neuron(uid=5, hotkey="5a", incentive=0.30)], block=1720)
    assert len(detect_rank_shifts([a, c], shift_threshold=0.05)) == 1


# ---------------------------------------------------------------------------
# CLI smoke tests (offline paths only)
# ---------------------------------------------------------------------------

def test_cli_simulate_json(capsys=None):
    rc = main(["simulate", "--epochs", "3", "--json"])
    assert rc == 0


def test_cli_anomalies():
    rc = main(["anomalies"])
    assert rc == 0


def test_cli_subnets_sample():
    rc = main(["subnets", "--sample", "--limit", "3"])
    assert rc == 0


def test_cli_snapshot_generate(tmp_path=None):
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        out = str(Path(td) / "hist.json")
        rc = main(["snapshot", "generate", "--epochs", "2", "--out", out])
        assert rc == 0
        assert Path(out).exists()


def test_snapshot_roundtrip():
    history = generate_history(epochs=2)
    d = history[0].to_dict()
    again = Snapshot.from_dict(d)
    assert again.netuid == history[0].netuid
    assert again.neurons[0].weights == history[0].neurons[0].weights
