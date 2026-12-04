"""Tests for the Yuma consensus simulator core.

Includes hand-computed known-answer vectors for a small 3-validator /
3-miner case, plus property tests (emission conservation, cabal
resistance under minority stake, parameter validation).
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from subnetscope.yuma import (
    YumaParams,
    cabal_capture,
    gini,
    run_epoch,
    simulate,
    stake_weighted_consensus,
    sweep_parameter,
)


def approx(a, b, tol=1e-9):
    return abs(a - b) <= tol


# ---------------------------------------------------------------------------
# stake-weighted consensus (the kappa median)
# ---------------------------------------------------------------------------

def test_consensus_median_equal_stake():
    # Equal stakes: kappa=0.5 -> the middle weight when sorted descending.
    assert stake_weighted_consensus([0.9, 0.5, 0.1], [1, 1, 1], 0.5) == 0.5


def test_consensus_whale_dominates():
    # One validator holds 80% of stake: its weight is the consensus.
    assert stake_weighted_consensus([0.2, 0.9], [8, 2], 0.5) == 0.2


def test_consensus_kappa_one_is_minimum():
    # kappa=1 requires all stake to support the weight -> the minimum.
    assert stake_weighted_consensus([0.9, 0.5, 0.1], [1, 1, 1], 1.0) == 0.1


def test_consensus_zero_stake():
    assert stake_weighted_consensus([0.9, 0.5], [0, 0], 0.5) == 0.0


# ---------------------------------------------------------------------------
# Hand-computed epoch
#
# Stakes: [0.5, 0.3, 0.2] (already normalized)
# Weights (rows normalized):
#   V0: [0.6, 0.3, 0.1]
#   V1: [0.2, 0.5, 0.3]
#   V2: [0.1, 0.1, 0.8]
# kappa = 0.5, kappa_high = 1, alpha = 1 (bonds jump to clipped weights),
# beta = 0, miner ratio 0.5, emission 100.
#
# Consensus per miner (weights sorted desc, accumulate stake to >= 0.5):
#   M0: (0.6, .5) -> cum .5 >= .5 => 0.6
#   M1: (0.5, .3), (0.3, .5) -> cum .3, .8 => 0.3
#   M2: (0.8, .2), (0.3, .3), (0.1, .5) -> cum .2, .5 >= .5 => 0.3
# Clipped:
#   V0: [0.6, 0.3, 0.1]  (nothing clipped)
#   V1: [0.2, 0.3, 0.3]  (M1 clipped 0.5->0.3)
#   V2: [0.1, 0.1, 0.3]  (M2 clipped 0.8->0.3)
# Rank:
#   M0: .5*.6 + .3*.2 + .2*.1 = .38
#   M1: .5*.3 + .3*.3 + .2*.1 = .26
#   M2: .5*.1 + .3*.3 + .2*.3 = .20
# Prerank:
#   M0: .5*.6 + .3*.2 + .2*.1 = .38
#   M1: .5*.3 + .3*.5 + .2*.1 = .32
#   M2: .5*.1 + .3*.3 + .2*.8 = .30
# Trust: [1.0, .26/.32=.8125, .20/.30=.6667]
# Bonds (alpha=1) = clipped weights.
# Incentive raw = rank = [.38, .26, .20]; sum .84
# Incentive = [.452381, .309524, .238095]
# Dividends raw_i = sum_j B_ij * incentive_j:
#   V0: .6*.452381 + .3*.309524 + .1*.238095 = .388095
#   V1: .2*.452381 + .3*.309524 + .3*.238095 = .254762
#   V2: .1*.452381 + .1*.309524 + .3*.238095 = .147619
# Dividends normalized (sum .790476): [.491071, .322321, .186607]
# ---------------------------------------------------------------------------

STAKES = [0.5, 0.3, 0.2]
WEIGHTS = [[0.6, 0.3, 0.1], [0.2, 0.5, 0.3], [0.1, 0.1, 0.8]]
PARAMS = YumaParams(kappa=0.5, kappa_high=1.0, bonds_moving_average=1.0,
                    bonds_penalty=0.0, miner_emission_ratio=0.5)


def test_hand_computed_epoch():
    r = run_epoch(STAKES, WEIGHTS, PARAMS, emission=100.0)
    assert all(approx(a, b, 1e-6) for a, b in zip(r.consensus, [0.6, 0.3, 0.3]))
    assert all(approx(a, b, 1e-6) for a, b in zip(r.rank, [0.38, 0.26, 0.20]))
    assert all(approx(a, b, 1e-6) for a, b in zip(r.prerank, [0.38, 0.32, 0.30]))
    assert all(approx(a, b, 1e-6) for a, b in zip(r.trust, [1.0, 0.8125, 2 / 3]))
    assert all(approx(a, b, 1e-6)
               for a, b in zip(r.incentive, [0.38 / 0.84, 0.26 / 0.84, 0.20 / 0.84]))
    div_raw = [0.3880952381, 0.2547619048, 0.1476190476]
    total = sum(div_raw)
    assert all(approx(a, b / total, 1e-6) for a, b in zip(r.dividends, div_raw))
    # Emission split: 50 to miners by incentive, 50 to validators by dividends.
    assert approx(sum(r.miner_emission), 50.0)
    assert approx(sum(r.validator_emission), 50.0)
    assert approx(r.miner_emission[0], 50 * 0.38 / 0.84, 1e-6)


def test_validator_trust_reflects_clipping():
    r = run_epoch(STAKES, WEIGHTS, PARAMS)
    assert approx(r.validator_trust[0], 1.0)          # nothing clipped
    assert approx(r.validator_trust[1], 0.8)          # lost 0.2 of 1.0
    assert approx(r.validator_trust[2], 0.5)          # lost 0.5 of 1.0


def test_bonds_penalty_punishes_clipped_validator():
    penalized = YumaParams(kappa=0.5, bonds_moving_average=1.0, bonds_penalty=1.0)
    r = run_epoch(STAKES, WEIGHTS, penalized)
    # V2 had 50% clipped -> its bonds halved vs the unpenalized run.
    base = run_epoch(STAKES, WEIGHTS, PARAMS)
    assert approx(r.bonds[2][0], base.bonds[2][0] * 0.5, 1e-9)
    assert approx(r.bonds[0][0], base.bonds[0][0], 1e-9)  # V0 unclipped


def test_bonds_carry_over_epochs():
    params = YumaParams(kappa=0.5, bonds_moving_average=0.5)
    sim = simulate(STAKES, WEIGHTS, params, epochs=5)
    assert len(sim.epochs) == 5
    # Bonds converge toward clipped weights over epochs.
    first = sim.epochs[0].bonds[0][0]
    last = sim.epochs[-1].bonds[0][0]
    assert last > first  # moving from 0 toward 0.6


def test_emission_conservation_multi_epoch():
    sim = simulate(STAKES, WEIGHTS, PARAMS, epochs=10, emission_per_epoch=7.0)
    assert approx(sum(sim.total_miner_emission()), 35.0)
    assert approx(sum(sim.total_validator_emission()), 35.0)


def test_kappa_high_scales_clip():
    params = YumaParams(kappa=0.5, kappa_high=2.0, bonds_moving_average=1.0)
    r = run_epoch(STAKES, WEIGHTS, params)
    # M2 consensus 0.3 * 2 = 0.6 -> V2's 0.8 clips to 0.6 instead of 0.3.
    assert approx(r.clipped_weights[2][2], 0.6, 1e-9)


def test_minority_cabal_cannot_capture():
    # 5 honest validators (stake 1 each) vs 1 cabal validator (stake 1):
    # cabal has ~17% stake, far below kappa=0.5. Its miners' capture
    # premium must stay small.
    stakes = [1.0] * 6
    honest = [[0.5, 0.3, 0.2]] * 6
    out = cabal_capture(stakes, honest, cabal_validators=[5], cabal_miners=[2],
                        params=YumaParams(kappa=0.5, bonds_moving_average=0.9),
                        epochs=20)
    assert out["cabal_stake_share"] < 0.2
    assert out["capture_premium"] < 0.05


def test_majority_cabal_captures_more():
    # With >50% stake the cabal IS the consensus: premium must be large.
    stakes = [10.0, 10.0, 1.0, 1.0]
    honest = [[0.5, 0.3, 0.2]] * 4
    out = cabal_capture(stakes, honest, cabal_validators=[0, 1], cabal_miners=[2],
                        params=YumaParams(kappa=0.5, bonds_moving_average=0.9),
                        epochs=20)
    assert out["cabal_stake_share"] > 0.9
    assert out["capture_premium"] > 0.3


def test_gini_bounds():
    assert gini([1, 1, 1, 1]) == 0.0
    assert gini([0, 0, 0, 4]) > 0.7
    assert gini([]) == 0.0


def test_sweep_parameter_shapes():
    out = sweep_parameter(STAKES, WEIGHTS, PARAMS, "kappa", [0.3, 0.5, 0.9],
                          epochs=3)
    assert [s["value"] for s in out] == [0.3, 0.5, 0.9]
    assert all(0.0 <= s["incentive_gini"] <= 1.0 for s in out)


def test_param_validation():
    for bad in ({"kappa": 0}, {"kappa": 1.5}, {"bonds_moving_average": 2},
                {"bonds_penalty": -0.1}, {"miner_emission_ratio": 1.2}):
        try:
            YumaParams(**bad).validate()
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {bad}")


def test_shape_validation():
    try:
        run_epoch([1.0], [[0.5, 0.5], [0.5, 0.5]], PARAMS)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError on row/stake mismatch")
    try:
        run_epoch([], [], PARAMS)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError on empty stakes")


def test_zero_weights_do_not_crash():
    r = run_epoch([1.0, 1.0], [[0.0, 0.0], [0.0, 0.0]], PARAMS)
    assert all(math.isfinite(v) for v in r.incentive)
    assert sum(r.incentive) == 0.0
