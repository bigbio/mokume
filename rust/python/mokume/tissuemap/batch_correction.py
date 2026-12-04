"""
ComBat batch correction with NaN-safe handling, run by the Rust kernel.
"""

from __future__ import annotations

import importlib
import logging

import numpy as np

combat_matrix = getattr(importlib.import_module("mokume._mokume"), "combat_matrix")

logger = logging.getLogger(__name__)


def _batches_valid(
    batch_labels: np.ndarray,
    min_batches: int = 2,
    min_per_batch: int = 2,
) -> bool:
    """Check that batch labels satisfy minimum requirements."""
    unique, counts = np.unique(batch_labels, return_counts=True)
    return bool(len(unique) >= min_batches and (counts >= min_per_batch).all())


def run_combat(log2_data: np.ndarray, batch_labels: np.ndarray) -> np.ndarray:
    """Run ComBat on a matrix with missing values.

    The kernel estimates each protein's batch effect from its observed cells,
    so missing cells stay missing and a protein absent from a whole batch is
    still corrected in the batches that observe it. A protein whose correction
    is undefined, because a batch it is observed in has too few observations to
    estimate its priors, keeps its measured values, as in the pipeline's
    ComBat step.

    Parameters
    ----------
    log2_data : np.ndarray
        Samples (rows) x proteins (columns), log2 scale.
    batch_labels : np.ndarray
        Batch label per sample.

    Returns
    -------
    np.ndarray
        Batch-corrected matrix, same shape and missing cells.
    """
    _, batch_codes = np.unique(batch_labels, return_inverse=True)
    # The kernel takes proteins (rows) x samples (columns).
    corrected = np.asarray(
        combat_matrix(log2_data.T.tolist(), batch_codes.tolist()), dtype=float
    ).T
    undefined = (np.isnan(corrected) & ~np.isnan(log2_data)).any(axis=0)
    if undefined.any():
        logger.warning(
            "ComBat left %d proteins uncorrected: a batch had too few observations",
            int(undefined.sum()),
        )
        corrected[:, undefined] = log2_data[:, undefined]
    return corrected


def batch_correct(
    log2_matrix: np.ndarray,
    sample_ids: np.ndarray,
    batch_labels: np.ndarray,
) -> np.ndarray:
    """Apply batch correction if batches are valid.

    Parameters
    ----------
    log2_matrix : np.ndarray
        Samples x proteins, log2 scale.
    sample_ids : np.ndarray
        Sample identifiers.
    batch_labels : np.ndarray
        Batch label per sample.

    Returns
    -------
    np.ndarray
        Corrected (or original) matrix.
    """
    if not _batches_valid(batch_labels):
        logger.warning(
            "Batch correction skipped: need >= 2 batches with >= 2 "
            "samples each (got %d unique batches)",
            len(np.unique(batch_labels)),
        )
        return log2_matrix

    logger.info(
        "Running ComBat: %d samples, %d batches",
        len(sample_ids),
        len(np.unique(batch_labels)),
    )
    corrected = run_combat(log2_matrix, batch_labels)
    logger.info("Batch correction done")
    return corrected
