"""Integration tests for the mokume wheel API using real fixture data.

Exercises the Rust compute kernel through the Python wrappers with actual
peptide/feature parquet and CSV files, verifying that the end-to-end pipeline
produces valid output.
"""

import os
from pathlib import Path

import pytest

import mokume

EXAMPLE = os.path.join(os.path.dirname(__file__), "example")
PEPTIDES_CSV = os.path.join(EXAMPLE, "peptides_small.csv")
FEATURE_PARQUET = os.path.join(EXAMPLE, "feature_wide.parquet")
NEW_QPX_PARQUET = os.path.join(EXAMPLE, "feature_wide_new_qpx.parquet")
NEW_QPX_SDRF = os.path.join(EXAMPLE, "sdrf_new_qpx.tsv")

pd = pytest.importorskip("pandas")


@pytest.fixture
def peptides_parquet(tmp_path):
    pytest.importorskip("pyarrow")  # pandas needs an engine to write parquet
    df = pd.read_csv(PEPTIDES_CSV)
    path = tmp_path / "peptides.parquet"
    df.to_parquet(str(path), index=False)
    return str(path)


class TestPeptides2Protein:
    """peptides2protein with various quantification methods."""

    @pytest.mark.parametrize("method", ["sum", "top3"])
    def test_basic_methods(self, tmp_path, method):
        output = str(tmp_path / f"{method}.tsv")
        mokume.peptides2protein(
            peptides=PEPTIDES_CSV,
            quant_method=method,
            output=output,
        )
        assert os.path.exists(output)
        df = pd.read_csv(output, sep="\t")
        assert len(df) > 0
        assert "ProteinName" in df.columns

    def test_parquet_input(self, tmp_path, peptides_parquet):
        output = str(tmp_path / "from_parquet.tsv")
        mokume.peptides2protein(
            peptides=peptides_parquet,
            quant_method="sum",
            output=output,
        )
        assert os.path.exists(output)
        df = pd.read_csv(output, sep="\t")
        assert len(df) > 0

    def test_csv_vs_parquet_consistent(self, tmp_path, peptides_parquet):
        csv_out = str(tmp_path / "csv.tsv")
        pq_out = str(tmp_path / "pq.tsv")
        mokume.peptides2protein(
            peptides=PEPTIDES_CSV,
            quant_method="sum",
            output=csv_out,
        )
        mokume.peptides2protein(
            peptides=peptides_parquet,
            quant_method="sum",
            output=pq_out,
        )
        df_csv = pd.read_csv(csv_out, sep="\t")
        df_pq = pd.read_csv(pq_out, sep="\t")
        assert set(df_csv["ProteinName"]) == set(df_pq["ProteinName"])

    def test_topn_with_custom_n(self, tmp_path):
        # N is spelled in the method name. This used to read `quant_method="top3",
        # topn_n=5` and still produce Top5 -- the digits in the name were inert
        # and the companion option won. Both spellings of N are gone now.
        output = str(tmp_path / "top5.tsv")
        mokume.peptides2protein(
            peptides=PEPTIDES_CSV,
            quant_method="top5",
            output=output,
        )
        assert os.path.exists(output)
        df = pd.read_csv(output, sep="\t")
        assert len(df) > 0


class TestFeatures2Proteins:
    """features2proteins with QPX-format feature parquet."""

    def test_basic_run(self, tmp_path):
        output = str(tmp_path / "proteins.csv")
        mokume.features2proteins(
            parquet=NEW_QPX_PARQUET,
            output=output,
            sdrf=NEW_QPX_SDRF,
            quant_method="sum",
            min_unique=1,
        )
        assert os.path.exists(output)
        df = pd.read_csv(output)
        assert len(df) > 0


@pytest.fixture
def scored_qpx(tmp_path):
    """Two measured LFQ rows with a low and a high search score."""
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    parquet = tmp_path / "scored.feature.parquet"
    sdrf = tmp_path / "samples.tsv"
    sdrf.write_text(
        "source name\tcomment[data file]\tcomment[label]\tfactor value[condition]\n"
        "run_a\trun_a.raw\tlabel free sample\tcase\n"
        "run_b\trun_b.raw\tlabel free sample\tcase\n",
        encoding="utf-8",
    )
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "sequence": sequence,
                    "peptidoform": sequence,
                    "pg_accessions": ["P1"],
                    "anchor_protein": "P1",
                    "charge": 2,
                    "run_file_name": run,
                    "unique": True,
                    "is_decoy": False,
                    "intensities": [{"label": "LFQ", "intensity": intensity}],
                    "additional_scores": [
                        {
                            "score_name": "qvalue",
                            "score_value": qvalue,
                            "higher_better": False,
                        }
                    ],
                }
                for sequence, run, intensity, qvalue in [
                    ("PEPTIDEA", "run_a", 10.0, 0.01),
                    ("PEPTIDEB", "run_b", 20.0, 0.2),
                ]
            ]
        ),
        parquet,
    )
    return parquet, sdrf


class TestFeatures2Peptides:
    """features2peptides converts feature parquet to peptide-level output."""

    def test_basic_run(self, tmp_path):
        output = str(tmp_path / "peptides.csv")
        mokume.features2peptides(
            parquet=FEATURE_PARQUET,
            output=output,
        )
        assert os.path.exists(output)
        df = pd.read_csv(output)
        assert len(df) > 0

    @pytest.mark.parametrize("method", ["global-median", "condition-median"])
    @pytest.mark.parametrize(("threshold", "samples"), [(0.05, ["run_a"]), (0.001, [])])
    def test_sample_without_passing_rows_is_skipped(
        self, tmp_path, scored_qpx, method, threshold, samples
    ):
        """CSV and Parquet both omit samples with no remaining scores."""
        parquet, sdrf = scored_qpx
        output = tmp_path / "peptides.csv"
        mokume.features2peptides(
            parquet=str(parquet),
            sdrf=str(sdrf),
            output=str(output),
            filter_score="qvalue=" + str(threshold),
            min_unique=1,
            sample_normalization=method,
            save_parquet=True,
        )
        assert pd.read_csv(output)["SampleID"].tolist() == samples
        assert (
            pd.read_parquet(output.with_suffix(".parquet"))["SampleID"].tolist()
            == samples
        )


class TestRunGeneric:
    """mokume.run() with explicit argument lists."""

    def test_run_peptides2protein(self, tmp_path):
        output = str(tmp_path / "run_out.tsv")
        mokume.run(
            [
                "quantify",
                "peptides2protein",
                "--peptides",
                PEPTIDES_CSV,
                "--quant-method",
                "sum",
                "--output",
                output,
            ]
        )
        assert os.path.exists(output)


def _write_sdrf(path: Path, rows: list[dict]) -> None:
    pd.DataFrame(rows).to_csv(path, sep="\t", index=False)


def test_lfq_msstats_runs_end_to_end(tmp_path):
    """LFQ MSstats rows resolve through SDRF and reach protein output."""
    sdrf = tmp_path / "input.sdrf.tsv"
    msstats = tmp_path / "input_msstats_in.csv"
    output = tmp_path / "proteins.csv"
    _write_sdrf(
        sdrf,
        [
            {
                "source name": "S1",
                "comment[data file]": "run.raw.one.raw",
                "comment[label]": "AC=MS:1002038;NT=label free sample",
                "comment[technical replicate]": "1",
                "comment[fraction identifier]": "1",
                "characteristics[biological replicate]": "1",
                "factor value[condition]": "A",
            },
            {
                "source name": "S2",
                "comment[data file]": "run.raw.two.mzML",
                "comment[label]": "AC=MS:1002038;NT=label free sample",
                "comment[technical replicate]": "1",
                "comment[fraction identifier]": "1",
                "characteristics[biological replicate]": "1",
                "factor value[condition]": "B",
            },
        ],
    )
    pd.DataFrame(
        [
            {
                "ProteinName": "P1",
                "PeptideSequence": "PEPTIDEK",
                "PrecursorCharge": 2,
                "Run": 1,
                "Intensity": 100.0,
                "Reference": r"C:\data\run.raw.one.raw",
            },
            {
                "ProteinName": "P1",
                "PeptideSequence": "PEPTIDEK",
                "PrecursorCharge": 2,
                "Run": 2,
                "Intensity": 200.0,
                "Reference": "run.raw.two.mzML",
            },
        ]
    ).to_csv(msstats, index=False)

    mokume.features2proteins(
        msstats=str(msstats),
        sdrf=str(sdrf),
        output=str(output),
        quant_method="sum",
        min_unique=1,
        run_normalization="none",
        sample_normalization="none",
    )

    row = pd.read_csv(output).set_index("ProteinName").loc["P1"]
    assert row["S1"] == 100.0
    assert row["S2"] == 200.0


def test_numeric_factor_and_pooled_replicate_load(tmp_path):
    """SDRF numeric factor values and pooled biological replicates load."""
    sdrf = tmp_path / "input.sdrf.tsv"
    msstats = tmp_path / "input_msstats_in.csv"
    output = tmp_path / "proteins.csv"
    _write_sdrf(
        sdrf,
        [
            {
                "source name": sample,
                "comment[data file]": f"{sample}.raw",
                "comment[label]": "label free sample",
                "comment[technical replicate]": "1",
                "comment[fraction identifier]": "1",
                "characteristics[biological replicate]": replicate,
                "factor value[dose]": dose,
            }
            for sample, replicate, dose in [("S1", "1", 10), ("S2", "pooled", 20)]
        ],
    )
    pd.DataFrame(
        [
            {
                "ProteinName": "P1",
                "PeptideSequence": "PEPTIDEK",
                "PrecursorCharge": 2,
                "Intensity": intensity,
                "Reference": f"{sample}.mzML",
            }
            for sample, intensity in [("S1", 100.0), ("S2", 200.0)]
        ]
    ).to_csv(msstats, index=False)

    mokume.features2proteins(
        msstats=str(msstats),
        sdrf=str(sdrf),
        output=str(output),
        quant_method="sum",
        min_unique=1,
        run_normalization="none",
        sample_normalization="none",
    )

    row = pd.read_csv(output).set_index("ProteinName").loc["P1"]
    assert row["S1"] == 100.0
    assert row["S2"] == 200.0


def test_msstats_rejects_nonfinite_intensity(tmp_path):
    """Non-finite source values must not become quantified zeroes."""
    sdrf = tmp_path / "input.sdrf.tsv"
    sdrf.write_text(
        "source name\tcomment[data file]\tcomment[label]\n"
        "S1\trun.raw\tlabel free sample\n",
        encoding="utf-8",
    )
    msstats = tmp_path / "input_msstats_in.csv"
    msstats.write_text(
        "ProteinName,PeptideSequence,Charge,Reference,Intensity\n"
        "P1,PEPTIDEK,2,run,NaN\n",
        encoding="utf-8",
    )
    with pytest.raises(
        RuntimeError, match="invalid input:.*Intensity is not a finite number"
    ):
        mokume.features2proteins(
            msstats=str(msstats), sdrf=str(sdrf), output=str(tmp_path / "proteins.csv")
        )


def test_correct_batches_rejects_invalid_sample_ids(tmp_path):
    """Reject sample identifiers that cannot be assigned to a batch."""
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    (input_dir / "synthetic.ibaq.tsv").write_text(
        "ProteinName\tSampleID\tPiBAQ\nP1\tinvalid sample\t15.0\n",
        encoding="utf-8",
    )
    with pytest.raises(
        RuntimeError, match="invalid input: Invalid sample IDs found in the data"
    ):
        mokume.correct_batches(
            input=str(input_dir),
            pattern="*ibaq.tsv",
            output=str(tmp_path / "unused.tsv"),
        )


def test_correct_batches_rejects_empty_input_directory(tmp_path):
    """Reject an input directory with no matching quantification files."""
    input_dir = tmp_path / "empty"
    input_dir.mkdir()
    with pytest.raises(RuntimeError, match="invalid input: No files found"):
        mokume.correct_batches(
            input=str(input_dir),
            pattern="*ibaq.tsv",
            output=str(tmp_path / "unused.tsv"),
        )


@pytest.mark.parametrize(
    "name", ["peptide_qvalue", "precursor_qvalue", "global_qvalue"]
)
def test_legacy_qvalue_score_entry_without_typed_column(tmp_path, scored_qpx, name):
    """QPX files without a typed q value retain named-list score lookup."""
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    parquet, _ = scored_qpx
    features = pq.read_table(parquet)
    scores = [
        [{"score_name": name, "score_value": value, "higher_better": False}]
        for value in [0.01, 0.2]
    ]
    features = features.set_column(
        features.schema.get_field_index("additional_scores"),
        "additional_scores",
        pa.array(scores),
    )
    pq.write_table(features, parquet)
    output = tmp_path / "peptides.csv"

    mokume.features2peptides(
        parquet=str(parquet),
        output=str(output),
        filter_score=f"{name}=0.05",
        min_unique=1,
        sample_normalization="none",
    )

    assert pd.read_csv(output)["PeptideCanonical"].tolist() == ["PEPTIDEA"]


def test_all_null_typed_qvalue_is_missing_score(tmp_path, scored_qpx):
    """An empty typed column must not fall back to additional scores."""
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    parquet, _ = scored_qpx
    features = pq.read_table(parquet)
    scores = [
        [{"score_name": "peptide_qvalue", "score_value": value, "higher_better": False}]
        for value in [0.01, 0.2]
    ]
    features = features.set_column(
        features.schema.get_field_index("additional_scores"),
        "additional_scores",
        pa.array(scores),
    )
    features = features.append_column(
        "peptide_qvalue", pa.array([None, None], type=pa.float64())
    )
    pq.write_table(features, parquet)
    with pytest.raises(
        RuntimeError, match="no non-null values for QPX score `peptide_qvalue`"
    ):
        mokume.features2peptides(
            parquet=str(parquet),
            output=str(tmp_path / "peptides.csv"),
            filter_score="peptide_qvalue=0.05",
            min_unique=1,
            sample_normalization="none",
        )


@pytest.mark.parametrize("tmt", [False, True])
def test_run_mapping_reaches_protein_matrix(tmp_path, scored_qpx, tmt):
    """Quantification uses mapped sample columns for both run-view layouts."""
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    parquet, _ = scored_qpx
    features = pq.read_table(parquet)
    runs = ["run_a", "run_a"] if tmt else ["run_a", "run_b"]
    labels = ["TMT126", "TMT127"] if tmt else ["LFQ", "LFQ"]
    features = features.set_column(
        features.schema.get_field_index("run_file_name"),
        "run_file_name",
        pa.array(runs),
    )
    features = features.set_column(
        features.schema.get_field_index("intensities"),
        "intensities",
        pa.array(
            [
                [{"label": label, "intensity": intensity}]
                for label, intensity in zip(labels, [10.0, 20.0], strict=True)
            ]
        ),
    )
    pq.write_table(features, parquet)

    samples = [
        {
            "sample_accession": f"S{i}" if tmt else "S",
            "label": label,
            "biological_replicate": 2,
            "technical_replicate": 3,
        }
        for i, label in enumerate(labels)
    ]
    records = (
        [{"run_file_name": "run_a", "fraction": "1", "samples": samples}]
        if tmt
        else [
            {"run_file_name": run, "fraction": str(i + 1), "samples": [sample]}
            for i, (run, sample) in enumerate(zip(runs, samples, strict=True))
        ]
    )
    run_path = tmp_path / "run.parquet"
    pq.write_table(pa.Table.from_pylist(records), run_path)
    output = tmp_path / "proteins.csv"

    mokume.features2proteins(
        parquet=str(parquet),
        output=str(output),
        run=str(run_path),
        quant_method="sum",
        min_unique=1,
        run_normalization="none",
        sample_normalization="none",
    )

    assert set(pd.read_csv(output).columns) == (
        {"ProteinName", "S0", "S1"} if tmt else {"ProteinName", "S"}
    )


def test_tissuemap_extra_directly_declares_its_imports():
    manifest = Path(__file__).resolve().parents[1] / "pyproject.toml"
    extra = (
        manifest.read_text(encoding="utf-8")
        .split("tissuemap = [", 1)[1]
        .split("]", 1)[0]
    )
    assert '"PyYAML' in extra
    assert '"scikit-learn"' in extra
