"""Focused tests for TissueMap QPX metadata handling."""

from __future__ import annotations

import pandas as pd
import pytest

pytest.importorskip("duckdb")
pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
groups = pytest.importorskip("mokume.io._protein_groups")
canonical_members = groups.canonical_members
protein_group_names = groups.protein_group_names
loader = pytest.importorskip("mokume.tissuemap.loader")
aggregate_tmt_with_duckdb = loader._aggregate_tmt_with_duckdb
detect_gis_accessions = loader._detect_gis_accessions
tmt_label_aliases = loader._tmt_label_aliases
TissueLoadOptions = loader.TissueLoadOptions
load_dataset = loader.load_dataset


def _write_samples(tmp_path, rows: list[dict[str, str]]) -> None:
    qpx_dir = tmp_path / "qpx_output"
    qpx_dir.mkdir()
    pd.DataFrame(rows).to_parquet(qpx_dir / "TEST.sample.parquet", index=False)


_REFERENCE_SAMPLE = {
    "organism_part": "not available",
    "pooled_sample": "SN=A_LUNG,B_LIVER",
}


def _write_tmt_samples(tmp_path, references=("gis",)) -> None:
    """Write a lung and a liver sample plus the given reference samples."""
    _write_samples(
        tmp_path,
        [
            {
                "sample_accession": "bio-a",
                "organism_part": "lung",
                "pooled_sample": "not pooled",
            },
            {
                "sample_accession": "bio-b",
                "organism_part": "liver",
                "pooled_sample": "not pooled",
            },
            *({"sample_accession": name, **_REFERENCE_SAMPLE} for name in references),
        ],
    )


def _write_tmt_features(tmp_path, features) -> None:
    """Write P1 features given as (sequence, run, [(label, intensity), ...])."""
    pd.DataFrame(
        [
            {
                "anchor_protein": "P1",
                "pg_accessions": ["P1"],
                "sequence": sequence,
                "run_file_name": run_name,
                "intensities": [
                    {"label": label, "intensity": value} for label, value in intensities
                ],
                "is_decoy": False,
            }
            for sequence, run_name, intensities in features
        ]
    ).to_parquet(tmp_path / "qpx_output" / "TEST.feature.parquet", index=False)


def _tmt_run_map(channels) -> pd.DataFrame:
    """Map each run's (label, sample) channels in QPX channel order."""
    return pd.DataFrame(
        [
            {
                "run_file_name": run_name,
                "tmt_label": label,
                "channel_index": str(index),
                "sample_accession": sample,
            }
            for run_name, labels in channels.items()
            for index, (label, sample) in enumerate(labels, start=1)
        ]
    )


def test_detect_gis_from_qpx_pooled_sample_metadata(tmp_path):
    """A real QPX pooled-sample value identifies the GIS channel."""
    _write_samples(
        tmp_path,
        [
            {
                "sample_accession": "bio",
                "organism_part": "lung",
                "pooled_sample": "not pooled",
            },
            {
                "sample_accession": "gis",
                "organism_part": "not available",
                "pooled_sample": "SN=A_LUNG,B_BREAST",
            },
        ],
    )

    assert detect_gis_accessions(tmp_path, "TEST") == {"gis"}


def test_detect_gis_from_organism_part_without_pool_column(tmp_path):
    """The organism-part fallback identifies a GIS without pool metadata."""
    _write_samples(
        tmp_path,
        [
            {
                "sample_accession": "bio",
                "organism_part": "liver",
            },
            {
                "sample_accession": "gis",
                "organism_part": "global internal standard",
            },
        ],
    )

    assert detect_gis_accessions(tmp_path, "TEST") == {"gis"}


def test_tmt_pg_numeric_channels_use_qpx_sample_order(tmp_path):
    """Numeric reporter labels follow QPX channel order deterministically."""
    _write_tmt_samples(tmp_path)
    _write_tmt_features(
        tmp_path, [("PEPTIDEK", "run-1", [("1", 10.0), ("2", 20.0), ("3", 5.0)])]
    )
    run_map = _tmt_run_map(
        {"run-1": [("TMT126", "bio-a"), ("TMT127N", "bio-b"), ("TMT131", "gis")]}
    )

    result = aggregate_tmt_with_duckdb(
        tmp_path,
        "TEST",
        None,
        run_map,
        n_jobs=24,
    ).set_index("sample_accession")

    assert result.loc["bio-a", "intensity"] == 2.0
    assert result.loc["bio-b", "intensity"] == 4.0


def test_canonical_numeric_tmt_labels_win_over_positional_aliases():
    """Explicit numeric labels take precedence over positional aliases."""
    run_map = pd.DataFrame(
        [
            {
                "run_file_name": "run-1",
                "tmt_label": "2",
                "channel_index": "1",
                "sample_accession": "bio-a",
            },
            {
                "run_file_name": "run-1",
                "tmt_label": "1",
                "channel_index": "2",
                "sample_accession": "bio-b",
            },
        ]
    )

    aliases = tmt_label_aliases(run_map).set_index(["run_file_name", "tmt_label"])

    assert aliases.index.is_unique
    assert aliases.loc[("run-1", "1"), "sample_accession"] == "bio-b"
    assert aliases.loc[("run-1", "2"), "sample_accession"] == "bio-a"


def test_duckdb_tmt_normalizes_each_run_by_its_reference_channel(tmp_path):
    """Streaming aggregation divides by the GIS channel of the same run."""
    _write_tmt_samples(tmp_path)
    _write_tmt_features(
        tmp_path,
        [
            (
                "PEPTIDEK",
                "run-1",
                [("TMT126", 10.0), ("TMT127N", 20.0), ("TMT131", 5.0)],
            ),
            (
                "PEPTIDEK",
                "run-2",
                [("TMT126", 30.0), ("TMT127N", 40.0), ("TMT131", 10.0)],
            ),
        ],
    )
    channels = [("TMT126", "bio-a"), ("TMT127N", "bio-b"), ("TMT131", "gis")]
    run_map = _tmt_run_map({"run-1": channels, "run-2": channels})
    streamed = aggregate_tmt_with_duckdb(
        tmp_path,
        "TEST",
        None,
        run_map,
        n_jobs=24,
    ).sort_values(["protein", "sample_accession"], ignore_index=True)
    # Each run divides by its own reference channel; the peptide's two
    # features give the median of their log ratios.
    expected = pd.DataFrame(
        {
            "protein": ["P1", "P1"],
            "sample_accession": ["bio-a", "bio-b"],
            "intensity": [(10.0 / 5.0 * 30.0 / 10.0) ** 0.5, 20.0 / 5.0],
        }
    )

    pd.testing.assert_frame_equal(streamed, expected)


def test_gis_value_does_not_grow_with_detected_peptides(tmp_path):
    """A sample with more detected peptides keeps its per-feature GIS ratio."""
    _write_tmt_samples(tmp_path, references=("gis-1", "gis-2"))
    # run-2 detects two peptides and averages its two reference channels.
    _write_tmt_features(
        tmp_path,
        [
            ("PEPTIDEK", "run-1", [("TMT126", 20.0), ("TMT131", 10.0)]),
            (
                "PEPTIDEK",
                "run-2",
                [("TMT126", 20.0), ("TMT130C", 8.0), ("TMT131", 12.0)],
            ),
            (
                "ANOTHERK",
                "run-2",
                [("TMT126", 40.0), ("TMT130C", 16.0), ("TMT131", 24.0)],
            ),
        ],
    )
    run_map = _tmt_run_map(
        {
            "run-1": [("TMT126", "bio-a"), ("TMT131", "gis-1")],
            "run-2": [("TMT126", "bio-b"), ("TMT130C", "gis-1"), ("TMT131", "gis-2")],
        }
    )

    result = aggregate_tmt_with_duckdb(
        tmp_path, "TEST", None, run_map, n_jobs=1
    ).set_index("sample_accession")

    assert result.loc["bio-a", "intensity"] == 2.0
    assert result.loc["bio-b", "intensity"] == 2.0


def test_gis_value_is_the_median_over_peptides_of_peptide_medians(tmp_path):
    """Features are summarised per peptide before the median over peptides."""
    _write_tmt_samples(tmp_path)
    # PEPTIDEK has three features at ratio 1 and ANOTHERK one at ratio 16. The
    # peptide log2 medians 0 and 4 give 2**2; a median over the four features
    # would give 2**0.
    runs = ("run-1", "run-2", "run-3")
    _write_tmt_features(
        tmp_path,
        [
            *(("PEPTIDEK", run, [("TMT126", 10.0), ("TMT131", 10.0)]) for run in runs),
            ("ANOTHERK", "run-1", [("TMT126", 160.0), ("TMT131", 10.0)]),
        ],
    )
    run_map = _tmt_run_map(
        {run: [("TMT126", "bio-a"), ("TMT131", "gis")] for run in runs}
    )

    result = aggregate_tmt_with_duckdb(
        tmp_path, "TEST", None, run_map, n_jobs=1
    ).set_index("sample_accession")

    assert result.loc["bio-a", "intensity"] == 4.0


@pytest.mark.parametrize(
    ("pooled", "expected"),
    [
        ("not pooled", {"bio-a": 30.0, "bio-b": 100.0, "bio-c": 30.0}),
        (None, {"bio-b": 2**1.5}),
    ],
)
def test_label_fallback_needs_missing_pool_metadata(tmp_path, pooled, expected):
    """TMT126 and TMT131 stand in for references only without pool metadata."""
    samples = [
        {"sample_accession": name, "organism_part": "lung"}
        for name in ("bio-a", "bio-b", "bio-c")
    ]
    if pooled is not None:
        samples = [{**sample, "pooled_sample": pooled} for sample in samples]
    _write_samples(tmp_path, samples)
    _write_tmt_features(
        tmp_path,
        [
            (
                "PEPTIDEK",
                "run-1",
                [("TMT126", 10.0), ("TMT127N", 20.0), ("TMT131", 10.0)],
            ),
            (
                "SAMPLEK",
                "run-1",
                [("TMT126", 20.0), ("TMT127N", 80.0), ("TMT131", 20.0)],
            ),
        ],
    )
    run_map = _tmt_run_map(
        {"run-1": [("TMT126", "bio-a"), ("TMT127N", "bio-b"), ("TMT131", "bio-c")]}
    )

    result = aggregate_tmt_with_duckdb(tmp_path, "TEST", None, run_map, n_jobs=1)

    values = dict(zip(result["sample_accession"], result["intensity"]))
    assert values == pytest.approx(expected)


def test_features_without_a_protein_group_are_skipped(tmp_path):
    """A feature with no protein group enters neither values nor annotations."""
    path = tmp_path / "ungrouped.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "pg_accessions": ["P1"],
                    "anchor_protein": "P1",
                    "run_file_name": "run1",
                    "is_decoy": False,
                    "intensities": [{"label": "LFQ", "intensity": 10.0}],
                },
                {
                    "pg_accessions": None,
                    "anchor_protein": None,
                    "run_file_name": "run1",
                    "is_decoy": False,
                    "intensities": [{"label": "LFQ", "intensity": 5.0}],
                },
            ]
        ),
        path,
    )
    result = loader._execute_aggregation(
        path,
        pd.DataFrame({"run_file_name": ["run1"], "sample_accession": ["S1"]}),
        1,
        loader._LFQ_AGGREGATION_QUERY,
    )

    assert result["protein"].tolist() == ["P1"]
    assert result.attrs["anchor_protein"] == {"P1": "P1"}


@pytest.mark.parametrize("legacy", [False, True])
def test_load_dataset_lfq_stays_on_existing_path(tmp_path, monkeypatch, legacy):
    """LFQ input remains on the established non-TMT loader path."""
    _write_samples(
        tmp_path,
        [
            {"sample_accession": "sample-a", "organism_part": "lung"},
            {"sample_accession": "sample-b", "organism_part": "liver"},
        ],
    )
    pd.DataFrame(
        [
            {
                "run_file_name": "run-1",
                "fraction": 1,
                "samples": [
                    {
                        "label": "label free sample",
                        "sample_accession": "sample-a",
                    }
                ],
            },
            {
                "run_file_name": "run-2",
                "fraction": 1,
                "samples": [
                    {
                        "label": "label free sample",
                        "sample_accession": "sample-b",
                    }
                ],
            },
        ]
    ).to_parquet(tmp_path / "qpx_output" / "TEST.run.parquet", index=False)
    pd.DataFrame(
        [
            {
                "anchor_protein": "P1",
                "pg_accessions": ["P1"],
                "run_file_name": "run-1",
                "intensities": [_lfq_intensity(10.0, legacy)],
                "is_decoy": False,
            },
            {
                "anchor_protein": "P1",
                "pg_accessions": ["P1"],
                "run_file_name": "run-2",
                "intensities": [_lfq_intensity(20.0, legacy)],
                "is_decoy": False,
            },
        ]
    ).to_parquet(tmp_path / "qpx_output" / "TEST.feature.parquet", index=False)

    def fail_if_tmt_path_is_used(*_args, **_kwargs):
        raise AssertionError("LFQ input unexpectedly entered the TMT loader")

    monkeypatch.setattr(
        loader,
        "_aggregate_tmt_with_duckdb",
        fail_if_tmt_path_is_used,
    )
    matrix, metadata = load_dataset(
        tmp_path, "TEST", options=TissueLoadOptions(n_jobs=24)
    )

    assert matrix.loc["P1", "sample-a"] == 10.0
    assert matrix.loc["P1", "sample-b"] == 20.0
    assert set(metadata["quant_type"]) == {"LFQ"}


def _lfq_intensity(value, legacy):
    """Keep the legacy layout without a label field in its Arrow struct."""
    metadata = (
        {"sample_accession": "unused", "channel": "LFQ"} if legacy else {"label": "LFQ"}
    )
    return {**metadata, "intensity": value}


def test_load_dataset_lfq_matches_exploded_sums(tmp_path):
    """Decoys, non-positive and NaN intensities and unmatched runs stay out of the sums."""
    _write_samples(
        tmp_path,
        [
            {"sample_accession": "sample-a", "organism_part": "lung"},
            {"sample_accession": "sample-b", "organism_part": "liver"},
        ],
    )
    pd.DataFrame(
        [
            {
                "run_file_name": run,
                "fraction": 1,
                "samples": [{"label": "label free sample", "sample_accession": sample}],
            }
            for run, sample in (
                ("run-1", "sample-a"),
                ("run-2", "sample-a"),
                ("run-3", "sample-b"),
            )
        ]
    ).to_parquet(tmp_path / "qpx_output" / "TEST.run.parquet", index=False)
    pd.DataFrame(
        [
            ("P1", "run-1", 10.0, False),
            ("P1", "run-1", 1.0, None),
            ("P1", "run-2", 5.0, False),
            ("P1", "run-3", 20.0, False),
            ("P1", "run-3", 7.0, True),
            ("P2", "run-3", 0.0, False),
            ("P2", "run-3", float("nan"), False),
            ("P3", "unknown-run", 9.0, False),
        ],
        columns=["anchor_protein", "run_file_name", "value", "is_decoy"],
    ).assign(
        intensities=lambda rows: [
            [{"label": "LFQ", "intensity": value}] for value in rows["value"]
        ]
    ).assign(
        pg_accessions=lambda frame: frame["anchor_protein"].map(lambda value: [value])
    ).drop(columns="value").to_parquet(
        tmp_path / "qpx_output" / "TEST.feature.parquet", index=False
    )

    matrix, metadata = load_dataset(
        tmp_path, "TEST", options=TissueLoadOptions(n_jobs=2)
    )

    assert matrix.to_dict() == {"sample-a": {"P1": 16.0}, "sample-b": {"P1": 20.0}}
    assert set(metadata["quant_type"]) == {"LFQ"}


def test_load_dataset_detects_tmt_from_feature_labels(tmp_path, monkeypatch):
    """TMT labels in the features switch to the TMT path when the run table has none."""
    _write_samples(
        tmp_path, [{"sample_accession": "sample-a", "organism_part": "lung"}]
    )
    pd.DataFrame(
        [
            {
                "run_file_name": "run-1",
                "fraction": 1,
                "samples": [
                    {"label": "label free sample", "sample_accession": "sample-a"}
                ],
            }
        ]
    ).to_parquet(tmp_path / "qpx_output" / "TEST.run.parquet", index=False)
    pd.DataFrame(
        [
            {
                "anchor_protein": "P1",
                "pg_accessions": ["P1"],
                "run_file_name": "run-1",
                "intensities": [{"label": "TMT126", "intensity": 10.0}],
                "is_decoy": False,
            }
        ]
    ).to_parquet(tmp_path / "qpx_output" / "TEST.feature.parquet", index=False)
    aggregated = pd.DataFrame(
        {"protein": ["P1"], "sample_accession": ["sample-a"], "intensity": [3.0]}
    )
    aggregated.attrs["anchor_protein"] = {"P1": "P1"}
    monkeypatch.setattr(loader, "_aggregate_tmt_with_duckdb", lambda *_args: aggregated)

    matrix, metadata = load_dataset(tmp_path, "TEST")

    assert matrix.loc["P1", "sample-a"] == 3.0
    assert matrix.attrs["anchor_protein"] == {"P1": "P1"}
    assert set(metadata["quant_type"]) == {"TMT"}


def _shared_anchor_groups(path):
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "sequence": "PEPTIDEA",
                    "pg_accessions": ["P1", "P2"],
                    "anchor_protein": "P1",
                    "run_file_name": "run_a",
                    "intensities": [{"label": "run_a", "intensity": 10.0}],
                    "is_decoy": False,
                },
                {
                    "sequence": "PEPTIDEB",
                    "pg_accessions": ["P1", "P3"],
                    "anchor_protein": "P1",
                    "run_file_name": "run_b",
                    "intensities": [{"label": "run_b", "intensity": 20.0}],
                    "is_decoy": False,
                },
            ]
        ),
        path,
    )


def test_group_identity_merges_orders_but_preserves_single_order():
    """Only an observed alternative order can change a group's name."""
    groups = pd.Series([["P2", "P1", "P2"], ["P1", "P2"], ["P4", "P3"]])
    assert protein_group_names(groups).tolist() == ["P1;P2", "P1;P2", "P4;P3"]
    assert protein_group_names(groups[::-1]).sort_index().tolist() == [
        "P1;P2",
        "P1;P2",
        "P4;P3",
    ]


def test_group_identity_keeps_decoy_apart_from_its_target():
    """A decoy shares its target's name but must not take over its members."""
    target, decoy = ["sp|P00001|ENTRY_HUMAN"], ["DECOY_sp|P00001|ENTRY_HUMAN"]
    assert canonical_members([target, decoy]) == [target, decoy]
    assert canonical_members([decoy, target]) == [decoy, target]
    # A row listing both keeps both, whatever their stored order.
    assert canonical_members([target + decoy, decoy + target]) == [decoy + target] * 2


def test_tissuemap_keeps_groups_with_shared_anchor(tmp_path):
    """TissueMap aggregates by the complete group identity."""
    path = tmp_path / "groups.parquet"
    _shared_anchor_groups(path)
    result = loader._execute_aggregation(
        path,
        pd.DataFrame({"unused": [1]}),
        1,
        "SELECT protein, sum(intensity) AS total FROM flat_input GROUP BY protein",
    ).set_index("protein")
    assert result["total"].to_dict() == {"P1;P2": 10.0, "P1;P3": 20.0}


def test_tissuemap_drops_imputed_labels(tmp_path):
    """Only the measured positive-intensity channels reach the flat view."""
    path = tmp_path / "imputed.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "pg_accessions": ["P1"],
                    "anchor_protein": "P1",
                    "run_file_name": "run1",
                    "is_decoy": False,
                    "imputed_labels": ["TMT126"],
                    "intensities": [
                        {"label": "TMT126", "intensity": 1000.0},
                        {"label": "TMT127", "intensity": 2000.0},
                        {"label": "UNMAPPED_ZERO", "intensity": 0.0},
                    ],
                },
                {
                    "pg_accessions": ["P2"],
                    "anchor_protein": "P2",
                    "run_file_name": "run1",
                    "is_decoy": False,
                    "imputed_labels": None,
                    "intensities": [
                        {"label": "TMT126", "intensity": 3000.0},
                        {"label": "TMT127", "intensity": 4000.0},
                    ],
                },
                {
                    "pg_accessions": ["P3"],
                    "anchor_protein": "P3",
                    "run_file_name": "run2",
                    "is_decoy": False,
                    "imputed_labels": [],
                    "intensities": [
                        {"label": "TMT126", "intensity": 1500.0},
                        {"label": "TMT127", "intensity": 2500.0},
                    ],
                },
            ]
        ),
        path,
    )
    count = loader._execute_aggregation(
        path, pd.DataFrame({"unused": [1]}), 1, "SELECT count(*) AS n FROM flat_input"
    )
    assert count["n"].tolist() == [5]
