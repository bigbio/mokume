"""Detect condition labels from SDRF metadata."""

import re
from collections import Counter

from mokume.core.constants import load_sdrf
from mokume.core.logger import get_logger

logger = get_logger("mokume.normalization.irs")


def _shorten_factor_label(raw_label: str) -> str:
    """Shorten verbose SDRF ontology-annotated factor value labels.

    Handles formats like
    ``CT=mixture;QY=12500 amol;CN=UPS1;CV=Standards Research Group``
    and returns the most informative short token (e.g. ``12500 amol``).
    Plain-text labels are returned unchanged.
    """
    if ";" not in raw_label or "=" not in raw_label:
        return raw_label
    parts: dict[str, str] = {}
    for token in raw_label.split(";"):
        if "=" in token:
            k, v = token.split("=", 1)
            parts[k.strip()] = v.strip()
    for key in ("QY", "CN", "NT"):
        if key in parts:
            return parts[key]
    return next(iter(parts.values()), raw_label)


def _condition_labels(values) -> dict[str, str]:
    """Label each factor value by its short form unless another value shares it.

    Two conditions such as ``QY=12500 amol;CN=UPS1`` and
    ``QY=12500 amol;CN=UPS2`` both shorten to ``12500 amol``; they keep their
    full values so they stay apart, as in the Rust differential expression.
    """
    values = set(values)
    shorts = {value: _shorten_factor_label(value) for value in values}
    shared = Counter(shorts.values())
    return {
        value: short if shared[short] == 1 else value for value, short in shorts.items()
    }


def detect_condition_from_sdrf(
    sdrf_path: str,
    factor_col: str | None = None,
) -> dict[str, str]:
    """
    Detect sample-to-condition mapping from an SDRF column.

    By default the first ``factor value[*]`` column is used. Pass
    ``factor_col`` to point at any other column (e.g. ``"characteristics[
    disease]"``) when the dataset's primary factor is not biologically
    informative for the contrast of interest (this happens with cell-line
    panels where ``factor value[cell line]`` has only one sample per group).

    Parameters
    ----------
    sdrf_path : str
        Path to the SDRF TSV file.
    factor_col : str, optional
        Explicit SDRF column to use as the condition source. When ``None``
        (default), the first ``factor value[*]`` column is used.

    Returns
    -------
    dict[str, str]
        Mapping from sample/run name to condition.  Keys include source
        names and, when ``comment[data file]`` is present, run file names
        (with and without extension, both original and upper-cased) so that
        the mapping works regardless of whether downstream code uses source
        names or run identifiers as column headers.
    """
    sdrf = load_sdrf(sdrf_path)

    if factor_col is None:
        factor_cols = [c for c in sdrf.columns if c.startswith("factor value[")]
        if not factor_cols:
            raise ValueError("No 'factor value[*]' columns found in SDRF")
        factor_col = factor_cols[0]
    elif factor_col not in sdrf.columns:
        raise ValueError(
            f"Column '{factor_col}' not in SDRF; available factor/characteristics: "
            + ", ".join(
                c
                for c in sdrf.columns
                if c.startswith("factor value[") or c.startswith("characteristics[")
            )
        )
    labels = _condition_labels(map(str, sdrf[factor_col]))
    sample_to_condition = {}
    for _, row in sdrf.drop_duplicates(subset=["source name"]).iterrows():
        sample_to_condition[row["source name"]] = labels[str(row[factor_col])]

    # Also map run file names to conditions for run-level protein matrices
    data_file_col = "comment[data file]"
    if data_file_col in sdrf.columns:
        for _, row in sdrf.iterrows():
            condition = labels[str(row[factor_col])]
            raw_name = str(row[data_file_col])
            # Strip any of the common MS raw-file extensions (single or
            # archive-wrapped) so the stem matches run-level matrix columns.
            stem = re.sub(
                r"\.(raw|mzML|mzXML|mgf|wiff|wiff2|wiff\.scan|baf|yep|fid|d|d\.zip|raw\.zip)$",
                "",
                raw_name,
                flags=re.IGNORECASE,
            )
            for variant in (raw_name, stem, raw_name.upper(), stem.upper()):
                if variant and variant not in sample_to_condition:
                    sample_to_condition[variant] = condition

    logger.info(
        "Condition mapping from '%s': %d entries",
        factor_col,
        len(sample_to_condition),
    )
    return sample_to_condition
