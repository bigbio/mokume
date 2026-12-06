"""Regression tests for TissueMap batch correction."""

import logging

import numpy as np
import pytest

from mokume.tissuemap import batch_correction


def _simulate_absent_proteins():
    """300 proteins in 3 batches of 4 samples with batch shifts 0, +2 and -1.5.

    The first 30 proteins are absent from the third batch.
    """
    rng = np.random.default_rng(0)
    labels = np.repeat(np.array(["a", "b", "c"]), 4)
    shifts = np.repeat([0.0, 2.0, -1.5], 4)
    levels = rng.normal(20.0, 2.0, size=300)
    data = levels + shifts[:, np.newaxis] + rng.normal(0.0, 0.5, size=(12, 300))
    data[8:, :30] = np.nan
    return data, labels


def _gap(matrix, proteins):
    """Mean difference between the second and first batch means."""
    second = matrix[4:8, proteins].mean(axis=0)
    first = matrix[:4, proteins].mean(axis=0)
    return float(np.mean(second - first))


def test_run_combat_corrects_proteins_absent_from_a_batch():
    data, labels = _simulate_absent_proteins()

    corrected = batch_correction.run_combat(data, labels)

    assert _gap(data, slice(0, 30)) == pytest.approx(2.0, abs=0.3)
    assert abs(_gap(corrected, slice(0, 30))) < 0.2
    assert abs(_gap(corrected, slice(30, None))) < 0.2
    np.testing.assert_array_equal(np.isnan(corrected), np.isnan(data))


@pytest.mark.parametrize("missing_rate", [0.3, 0.8])
def test_run_combat_keeps_observed_cells_finite(missing_rate):
    """Plexes missing whole proteins, single observations and sparse cells."""
    rng = np.random.default_rng(1)
    plexes, plex_size, proteins = 6, 10, 400
    labels = np.repeat(np.arange(plexes), plex_size)
    data = (
        rng.normal(20.0, 2.0, size=proteins)
        + np.repeat(rng.normal(0.0, 1.0, size=(plexes, 1)), plex_size, axis=0)
        + rng.normal(0.0, 0.5, size=(plexes * plex_size, proteins))
    )
    absent = np.repeat(rng.random((plexes, proteins)) < 0.4, plex_size, axis=0)
    data[absent | (rng.random(data.shape) < missing_rate)] = np.nan
    observed = ~np.isnan(data)

    corrected = batch_correction.run_combat(data, labels)

    assert np.isfinite(corrected[observed]).all()
    assert np.isnan(corrected[~observed]).all()


def test_run_combat_keeps_proteins_it_cannot_correct(caplog):
    """No protein is observed twice in the third batch, so its priors are undefined."""
    rng = np.random.default_rng(2)
    labels = np.repeat(np.array(["a", "b", "c"]), [4, 4, 2])
    data = rng.normal(20.0, 2.0, size=50) + rng.normal(0.0, 0.5, size=(10, 50))
    data[8, ::2] = np.nan
    data[9, 1::2] = np.nan

    with caplog.at_level(logging.WARNING, logger=batch_correction.__name__):
        corrected = batch_correction.run_combat(data, labels)

    np.testing.assert_array_equal(corrected, data)
    assert "ComBat left 50 proteins uncorrected" in caplog.text


def test_batch_correct_skips_a_batch_with_one_sample(caplog):
    data = np.arange(12.0).reshape(4, 3)

    with caplog.at_level(logging.WARNING, logger=batch_correction.__name__):
        result = batch_correction.batch_correct(
            data, np.arange(4), np.array(["a", "a", "a", "b"])
        )

    assert result is data
    assert "Batch correction skipped" in caplog.text


def test_combat_matrix_rejects_infinite_values():
    with pytest.raises(ValueError, match="finite or NaN"):
        batch_correction.combat_matrix([[1.0, np.inf, 2.0, 3.0]], [0, 0, 1, 1])
