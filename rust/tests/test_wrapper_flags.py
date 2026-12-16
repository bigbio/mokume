"""Tests for Python keyword-to-CLI flag conversion."""

from __future__ import annotations

import importlib
import json

import pytest

from mokume import _command_flags
from mokume._command_flags import flags_for


def test_rejects_unknown_wrapper_keyword() -> None:
    """Unknown Python wrapper keywords fail instead of becoming ignored flags."""
    with pytest.raises(TypeError, match="unexpected keyword"):
        flags_for("features2proteins", {"not_a_real_option": 1})


def test_paired_and_repeatable_options_use_their_real_shapes() -> None:
    """Paired and repeatable values expand into repeated canonical flags."""
    assert flags_for(
        "features2proteins",
        {
            "de_contrast": [("A", "B"), ("C", "D")],
            "irs_reference_sample": ["Pool A", "Pool B"],
        },
    ) == [
        "--de-contrast",
        "A",
        "B",
        "--de-contrast",
        "C",
        "D",
        "--irs-reference-sample",
        "Pool A",
        "--irs-reference-sample",
        "Pool B",
    ]


def test_boolean_uses_canonical_positive_flag() -> None:
    """A true boolean emits its positive flag while false emits nothing."""
    assert flags_for("features2proteins", {"keep_contaminants": True}) == [
        "--keep-contaminants"
    ]
    assert not flags_for("features2proteins", {"keep_contaminants": False})


def test_tissuemap_repeatable_option_uses_singular_flag() -> None:
    """Each TissueMap dataset is emitted with the singular repeatable flag."""
    assert flags_for("tissuemap", {"tmt_dataset": ["PXD1", "PXD2"]}) == [
        "--tmt-dataset",
        "PXD1",
        "--tmt-dataset",
        "PXD2",
    ]


def test_nonboolean_value_option_rejects_bool() -> None:
    """Booleans cannot silently stand in for scalar option values."""
    with pytest.raises(TypeError, match="expects a value"):
        flags_for("features2proteins", {"min_unique": False})


def test_python_name_matches_real_families_flag() -> None:
    """The Python families keyword maps to the installed CLI spelling."""
    assert flags_for("peptides2protein", {"families": "families.yaml"}) == [
        "--families",
        "families.yaml",
    ]


def test_tmt_correction_options_translate() -> None:
    """TMT correction and IRS keywords map to their CLI flags."""
    assert flags_for(
        "features2proteins",
        {
            "tmt_row_merge": "best-row",
            "tmt_impurity": "lot.tsv",
            "tmt_interference_floor": "auto",
            "irs_missing_reference": "plex-median",
        },
    ) == [
        "--tmt-row-merge",
        "best-row",
        "--tmt-impurity",
        "lot.tsv",
        "--tmt-interference-floor",
        "auto",
        "--irs-missing-reference",
        "plex-median",
    ]


def test_features2proteins_protein_fdr_keyword_maps_to_flag() -> None:
    """The protein FDR keyword reaches the features2proteins CLI flag."""
    assert flags_for("features2proteins", {"filter_protein_fdr": 0.01}) == [
        "--filter-protein-fdr",
        "0.01",
    ]


def test_features2proteins_intermediate_export_keywords_map_to_flags() -> None:
    """Intermediate export paths reach their Rust CLI flags."""
    assert flags_for(
        "features2proteins",
        {
            "export_unnormalized_peptides": "before-normalization.csv",
            "export_unimputed": "before-imputation.csv",
        },
    ) == [
        "--export-unnormalized-peptides",
        "before-normalization.csv",
        "--export-unimputed",
        "before-imputation.csv",
    ]


def test_pibaq_shared_peptide_options_translate() -> None:
    """piBAQ shared-peptide keywords map to their CLI flags."""
    assert flags_for(
        "features2proteins",
        {
            "pibaq_shared": "stable-ratio",
            "pibaq_family_rows": "all",
            "pibaq_evidence": "e.tsv",
        },
    ) == [
        "--pibaq-shared",
        "stable-ratio",
        "--pibaq-family-rows",
        "all",
        "--pibaq-evidence",
        "e.tsv",
    ]


def test_features2proteins_transferred_features_keyword_maps_to_flag() -> None:
    """The transferred-features keyword reaches the features2proteins CLI flag."""
    assert flags_for("features2proteins", {"transferred_features": "drop"}) == [
        "--transferred-features",
        "drop",
    ]


def test_wrappers_cover_every_native_flag() -> None:
    """Each wrapper accepts every native flag in the shape the command parses."""
    native = importlib.import_module("mokume._mokume")
    command_schema = getattr(native, "command_schema")
    for command in json.loads(command_schema()):
        name = command["path"][-1]
        flags = [flag for flag in command["flags"] if not flag["global"]]
        keys = {flag["long"].replace("-", "_") for flag in flags}
        booleans = {
            flag["long"].replace("-", "_")
            for flag in flags
            if flag["default"] == ["false"]
        }
        repeats = {flag["long"].replace("-", "_") for flag in flags if flag["repeat"]}
        wrapper_repeats = _command_flags._REPEAT.get(
            name, set()
        ) | _command_flags._PAIRED_REPEAT.get(name, set())
        assert keys - _command_flags._ALLOWED[name] == set(), name
        assert _command_flags._BOOLEAN[name] & keys == booleans, name
        assert wrapper_repeats & keys == repeats, name


def test_features2sites_repeatable_options_translate() -> None:
    """Localization paths and modifications repeat their singular flags."""
    assert flags_for(
        "features2sites",
        {
            "localization": ["plex1.psm.parquet", "runs/"],
            "modification": ["UNIMOD:21"],
            "max_local_flr": 0.05,
        },
    ) == [
        "--localization",
        "plex1.psm.parquet",
        "--localization",
        "runs/",
        "--modification",
        "UNIMOD:21",
        "--max-local-flr",
        "0.05",
    ]
