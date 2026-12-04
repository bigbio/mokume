"""Tests for the Rust adaptive FDR binding used by the agentic evaluator.

All p-value samples are drawn from seeded generators so every assertion below is
a fixed number, not a distributional guess.
"""

import importlib

import numpy as np
import pytest

_NATIVE_EXTENSION = importlib.import_module("mokume._mokume")
adjust_pvalues = getattr(_NATIVE_EXTENSION, "adjust_pvalues")
estimate_pi0 = getattr(_NATIVE_EXTENSION, "estimate_pi0")

LAMBDAS = np.arange(0.05, 0.96, 0.05)


def _adjust(pvalues, method):
    adjusted, used = adjust_pvalues(np.asarray(pvalues, dtype=float).tolist(), method)
    return np.asarray(adjusted), used


def _pi0(pvalues):
    return estimate_pi0(np.asarray(pvalues, dtype=float).tolist())


def _two_group_pvalues(n_null=900, n_alt=300, seed=0):
    """Anti-conservative p-values: uniform nulls plus a spike near 0."""
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.uniform(0, 1, n_null), rng.beta(0.3, 8.0, n_alt)])


def _mid_mass_pvalues(n=2000, seed=11):
    """Beta(2,2): pi0 well below 1 and n large, but no spike near 0."""
    return np.random.default_rng(seed).beta(2.0, 2.0, n)


def _conservative_pvalues(n=2000, seed=3):
    """Beta(3,1): right-skewed, which pins pi0 at the 1.0 boundary."""
    return np.random.default_rng(seed).beta(3.0, 1.0, n)


def test_adjust_pvalues_dispatches_all_three_methods():
    """Each of bh/bky/storey runs its own branch and reports itself as applied."""
    p = _two_group_pvalues()
    for method in ("bh", "bky", "storey"):
        adjusted, used = _adjust(p, method)
        assert used == method, f"{method} unexpectedly fell back to {used}"
        assert adjusted.shape == p.shape
        assert np.all((adjusted >= 0) & (adjusted <= 1))


def test_storey_and_bky_reject_more_than_bh_when_pi0_below_one():
    """With pi0 < 1 the adaptive procedures recover the budget BH wastes."""
    p = _two_group_pvalues()
    counts = {
        method: int((_adjust(p, method)[0] < 0.05).sum())
        for method in ("bh", "bky", "storey")
    }
    assert counts == {"bh": 137, "bky": 144, "storey": 155}


def test_unknown_method_is_rejected():
    with pytest.raises(ValueError, match="unknown FDR method"):
        _adjust(_two_group_pvalues(), "ihw")


def test_adjust_pvalues_aligns_nonfinite_input_to_nan():
    """Adjusted output keeps the input shape, with NaN where the input was not finite."""
    p = _two_group_pvalues()
    p[[5, 50, 500]] = [np.nan, np.inf, np.nan]
    adjusted, used = _adjust(p, "storey")
    assert used == "storey"
    assert np.all(np.isnan(adjusted[[5, 50, 500]]))
    assert np.isfinite(np.delete(adjusted, [5, 50, 500])).all()


@pytest.mark.parametrize(
    "pvalues",
    [
        _two_group_pvalues()[:99],  # too few hypotheses
        _mid_mass_pvalues(),  # not anti-conservative
        _conservative_pvalues(),  # pi0 at the boundary
    ],
    ids=["too_few", "not_anticonservative", "pi0_boundary"],
)
@pytest.mark.parametrize("method", ["bky", "storey"])
def test_adaptive_methods_fall_back_to_bh_when_pi0_is_unreliable(pvalues, method):
    adjusted, used = _adjust(pvalues, method)
    assert used == "bh"
    np.testing.assert_allclose(adjusted, _adjust(pvalues, "bh")[0])


def test_adjust_pvalues_all_nonfinite_returns_nan_without_fallback():
    """An all-NaN input yields all-NaN output and keeps the requested method name."""
    adjusted, used = _adjust(np.full(5, np.nan), "storey")
    assert used == "storey"
    assert np.all(np.isnan(adjusted))


def test_estimate_pi0_recovers_the_true_null_fraction():
    """With 900 nulls of 1200 the true pi0 is 0.75; the estimate lands near it."""
    assert _pi0(_two_group_pvalues()) == pytest.approx(0.75, abs=0.05)


def test_estimate_pi0_is_one_for_pure_nulls():
    p = np.random.default_rng(3).uniform(0, 1, 3000)
    assert _pi0(p) == pytest.approx(1.0, abs=0.05)


def test_estimate_pi0_skips_nonfinite_and_is_one_without_pvalues():
    p = _two_group_pvalues()
    assert _pi0(np.append(p, [np.nan, np.inf])) == pytest.approx(_pi0(p))
    assert _pi0([]) == 1.0
    assert _pi0([np.nan]) == 1.0


def test_pi0_is_raised_to_the_curve_minimum_when_the_smoother_drops_below_it():
    """This seed is one where the spline extrapolates under every observed point."""
    rng = np.random.default_rng(793)
    n_null = int(rng.integers(100, 600))
    n_alt = int(rng.integers(100, 900))
    a = float(rng.uniform(0.05, 0.5))
    b = float(rng.uniform(5.0, 40.0))
    p = np.concatenate([rng.uniform(0, 1, n_null), rng.beta(a, b, n_alt)])
    curve_min = min(float(np.mean(p >= lam) / (1.0 - lam)) for lam in LAMBDAS)
    assert curve_min == pytest.approx(0.2493, abs=1e-3)
    assert _pi0(p) == pytest.approx(curve_min)


@pytest.mark.parametrize("pvalues", [[-0.1, 0.05], [0.5, 1.2]])
def test_pvalues_outside_the_unit_interval_are_rejected(pvalues):
    """A negative or above-one p-value is invalid input, not a significant call."""
    for method in ("bh", "bky", "storey"):
        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            adjust_pvalues(pvalues, method)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        estimate_pi0(pvalues)
