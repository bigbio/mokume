"""Migrated analysis features: matrix imputation and the QC /
workflow-comparison HTML reports. Skipped unless the ``analysis`` extra
(scipy + scikit-learn) is installed.
"""

import os

import pytest

import mokume

pytest.importorskip("scipy")
pytest.importorskip("sklearn")
pd = pytest.importorskip("pandas")


def _matrix():
    """A 12-protein x 6-sample wide matrix (proteins as the index)."""
    values = [[float((i + 1) * (j + 2)) for j in range(6)] for i in range(12)]
    return pd.DataFrame(
        values,
        columns=[f"S{k + 1}" for k in range(6)],
        index=[f"P{i + 1}" for i in range(12)],
    )


def _conditions():
    return {f"S{k + 1}": ("A" if k < 3 else "B") for k in range(6)}


@pytest.mark.parametrize("from_csv", [False, True])
def test_impute_keeps_labels_and_fills_with_geometric_means(tmp_path, from_csv):
    frame = pd.DataFrame(
        [[1.0, 64.0], [16.0, 4.0], [float("nan"), float("nan")]],
        index=pd.Index(["P3", "P1", "P2"], name="Protein"),
        columns=["S2", "S1"],
    )
    source = tmp_path / "input.csv"
    if from_csv:
        frame.to_csv(source)
    output = tmp_path / "imputed.csv"

    result = mokume.impute(source if from_csv else frame, method="mean", output=output)

    expected = frame.copy()
    expected.loc["P2"] = [4.0, 16.0]
    pd.testing.assert_frame_equal(result, expected)
    pd.testing.assert_frame_equal(pd.read_csv(output, index_col=0), expected)


def test_conditions_sharing_a_short_label_stay_apart(tmp_path):
    from mokume.normalization.irs import detect_condition_from_sdrf

    sdrf = tmp_path / "sdrf.tsv"
    sdrf.write_text(
        "source name\tcomment[data file]\tfactor value[spiked compound]\n"
        "S1\tr1.raw\tCT=mixture;QY=12500 amol;CN=UPS1\n"
        "S2\tr2.raw\tCT=mixture;QY=12500 amol;CN=UPS2\n"
        "S3\tr3.raw\tCT=mixture;QY=50 amol;CN=UPS1\n"
    )
    conditions = detect_condition_from_sdrf(str(sdrf))
    assert conditions["S1"] == "CT=mixture;QY=12500 amol;CN=UPS1"
    assert conditions["r2"] == "CT=mixture;QY=12500 amol;CN=UPS2"
    assert conditions["S3"] == "50 amol"


def test_numeric_source_names_stay_text(tmp_path):
    from mokume.normalization.irs import detect_condition_from_sdrf

    sdrf = tmp_path / "sdrf.tsv"
    sdrf.write_text(
        "source name\tcomment[data file]\tfactor value[disease]\n"
        "01\tr1.raw\tnormal\n"
        "2\tr2.raw\ttumour\n"
    )
    conditions = detect_condition_from_sdrf(str(sdrf))
    assert conditions["01"] == "normal"
    assert conditions["2"] == "tumour"
    assert 2 not in conditions


def test_qc_report_writes_html(tmp_path):
    from mokume.reports.qc_report import generate_qc_report

    protein_df = _matrix().reset_index().rename(columns={"index": "ProteinName"})
    out = tmp_path / "qc.html"
    path = generate_qc_report(
        protein_df, _conditions(), output_html=str(out), title="t"
    )
    assert os.path.getsize(path) > 0


def test_workflow_comparison_writes_html(tmp_path):
    protein_df = _matrix().reset_index().rename(columns={"index": "ProteinName"})
    conditions = _conditions()
    out = tmp_path / "cmp.html"
    path = mokume.workflow_comparison(
        [
            {
                "name": "wfA",
                "protein_df": protein_df,
                "sample_to_condition": conditions,
            },
            {
                "name": "wfB",
                "protein_df": protein_df,
                "sample_to_condition": conditions,
            },
        ],
        output=str(out),
    )
    assert os.path.getsize(path) > 0


@pytest.mark.parametrize("identifiers", [("001", "002"), ("001", "NA")])
def test_impute_csv_preserves_literal_protein_ids(tmp_path, identifiers):
    source = tmp_path / "proteins.csv"
    first, second = identifiers
    source.write_text(
        f"ProteinName,S1,S2\n{first},4,16\n{second},NA,64\n", encoding="utf-8"
    )
    result = mokume.impute(source, method="mean")
    assert result.index.tolist() == list(identifiers)
    assert result.loc[second, "S1"] == 4.0


def test_zero_imputation_fills_linear_cells_with_one():
    frame = pd.DataFrame({"S1": [4.0, float("nan")], "S2": [16.0, 64.0]})
    pd.testing.assert_frame_equal(
        mokume.impute(frame, method="zero"),
        pd.DataFrame({"S1": [4.0, 1.0], "S2": [16.0, 64.0]}),
    )
