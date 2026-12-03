"""Regression tests for log2 protein matrices in the quantification pipelines."""

import json
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from mokume.core.dataset import QpxDataset
from mokume.normalization.irs import IRSNormalizer
from mokume.pipeline.config import (
    DEConfig,
    FilterConfig,
    ImputationConfig,
    InputConfig,
    IRSConfig,
    OutputConfig,
    PipelineConfig,
    QuantificationConfig,
)
from mokume.pipeline.features_to_proteins import QuantificationPipeline
from mokume.pipeline.runner import _export_anndata, run_pipeline
from mokume.pipeline.stages import (
    ImputationStage,
    NormalizationStage,
    PostprocessingStage,
)


@pytest.mark.parametrize(
    ("quant_method", "de_method"),
    [
        ("abd", "limma"),
        ("ratio", "ensemble"),
        ("abd", "ensemble"),
        ("ratio", "limma"),
        ("sum", "limma"),
        ("sum", "ensemble"),
    ],
)
def test_de_uses_the_quantification_scale(tmp_path, quant_method, de_method):
    samples = ["A1", "A2", "A3", "B1", "B2", "B3"]
    sdrf = tmp_path / "samples.tsv"
    pd.DataFrame(
        {"source name": samples, "factor value[condition]": ["A"] * 3 + ["B"] * 3}
    ).to_csv(sdrf, sep="\t", index=False)
    log2_values = np.array(
        [
            [-2.0, -1.0, 0.0, 0.0, 1.0, 2.0],
            [1.0, 2.0, 1.0, 3.0, 2.0, 2.0],
            [1.0, 4.0, 5.0, 2.0, 1.0, -1.0],
        ]
    )
    values = np.exp2(log2_values) if quant_method == "sum" else log2_values
    proteins = pd.DataFrame(values, columns=samples)
    proteins.insert(0, "ProteinName", ["P1", "P2", "P3"])
    config = PipelineConfig(
        InputConfig(parquet="unused.parquet", sdrf=str(sdrf)),
        quantification=QuantificationConfig(method=quant_method),
        de=DEConfig(
            enabled=True,
            method=de_method,
            contrasts=["A vs B"],
            ensemble_methods=["limma"] if de_method == "ensemble" else None,
            ensemble_min_k=1 if de_method == "ensemble" else 2,
        ),
    )
    result = PostprocessingStage(config).run_differential_expression(proteins)
    result = result["A-B"]["df"].set_index("ProteinName")
    assert result.at["P1", "log2FC"] == pytest.approx(-2.0)


def test_abd_imputes_only_nan_on_the_log2_scale():
    config = PipelineConfig(
        InputConfig(parquet="unused.parquet"),
        quantification=QuantificationConfig(method="abd"),
        imputation=ImputationConfig(enabled=True, method="mindet", quantile=0.0),
    )
    proteins = pd.DataFrame(
        {
            "ProteinName": ["P1", "P2", "P3"],
            "A": [-3.0, 0.0, np.nan],
            "B": [2.0, 3.0, 4.0],
        }
    )
    actual = ImputationStage(config).impute(proteins)
    assert actual["A"].tolist() == [-3.0, 0.0, -3.0]
    assert actual["B"].tolist() == [2.0, 3.0, 4.0]


@pytest.mark.parametrize("entry_point", [QuantificationPipeline, run_pipeline])
def test_ratio_rejects_imputation_before_loading(entry_point):
    config = PipelineConfig(
        InputConfig(parquet="unused.parquet", sdrf="unused.tsv"),
        quantification=QuantificationConfig(method="ratio"),
        imputation=ImputationConfig(enabled=True, method="mindet"),
    )
    with pytest.raises(
        ValueError, match="^ratio quantification cannot impute missing values$"
    ):
        entry_point(config)


@pytest.mark.parametrize(
    ("method", "expected"),
    [("abd", ["observed"]), ("ratio", ["observed"]), ("sum", ["infinite"])],
)
def test_coverage_counts_log2_zero(tmp_path, method, expected):
    sdrf = tmp_path / "samples.tsv"
    sdrf.write_text(
        "source name\tfactor value[condition]\nA\tcase\nB\tcase\n", encoding="utf-8"
    )
    proteins = pd.DataFrame(
        {
            "ProteinName": ["observed", "missing", "infinite"],
            "A": [0.0, np.nan, np.inf],
            "B": [-1.0, 2.0, 2.0],
        }
    )
    config = PipelineConfig(
        InputConfig(parquet="unused.parquet", sdrf=str(sdrf)),
        quantification=QuantificationConfig(method=method, coverage_threshold=1.0),
    )
    filtered = NormalizationStage(config).apply_coverage_filter(proteins)
    assert filtered["ProteinName"].tolist() == expected


def test_sample_correlation_uses_log2_for_registered_abd_method(tmp_path):
    sdrf = tmp_path / "samples.tsv"
    sdrf.write_text(
        "source name\tfactor value[condition]\nA\tcase\nB\tcase\n", encoding="utf-8"
    )
    proteins = pd.DataFrame(
        {
            "ProteinName": ["P1", "P2", "P3"],
            "A": [-2.0, -1.0, 0.0],
            "B": [-1.0, 0.0, 1.0],
        }
    )
    config = PipelineConfig(
        InputConfig(parquet="unused.parquet", sdrf=str(sdrf)),
        quantification=QuantificationConfig(
            method="tmt_abundance", sample_correlation_threshold=0.9
        ),
    )
    actual = NormalizationStage(config).apply_sample_correlation_filter(proteins)
    pd.testing.assert_frame_equal(actual, proteins)


@pytest.mark.parametrize("stat", ["mean", "median"])
@pytest.mark.parametrize("n_refs", [1, 2, 3])
def test_abd_irs_matches_linear_irs(tmp_path, stat, n_refs):
    references = [f"p1_{index + 1}" for index in range(n_refs)] + ["p2_1"]
    proteins = pd.DataFrame(
        {
            "p1_1": [-2.0, 0.0],
            "p1_2": [0.0, -1.0],
            "p1_3": [3.0, np.nan],
            "p2_1": [2.0, -2.0],
            "p1_4": [-3.0, 2.0],
            "p2_2": [0.0, 1.0],
        },
        index=pd.Index(["P1", "P2"], name="ProteinName"),
    )
    proteins = proteins[[*references, "p1_4", "p2_2"]]
    plexes = {sample: sample.split("_")[0] for sample in proteins}
    sdrf = tmp_path / "samples.tsv"
    pd.DataFrame({"source name": proteins.columns}).to_csv(sdrf, sep="\t", index=False)
    config = PipelineConfig(
        InputConfig(parquet="unused.parquet", sdrf=str(sdrf)),
        quantification=QuantificationConfig(method="abd"),
        irs=IRSConfig(
            enabled=True, reference_samples=references, stat=stat, remove_reference=True
        ),
    )
    linear = IRSNormalizer(references, stat=stat).fit_transform(
        np.exp2(proteins).reset_index(), plexes
    )
    expected = np.log2(linear.set_index("ProteinName")[["p1_4", "p2_2"]]).reset_index()
    actual = NormalizationStage(config).apply_irs(proteins.reset_index())
    pd.testing.assert_frame_equal(actual, expected)


@pytest.fixture
def ratio_input(tmp_path):
    parquet = tmp_path / "tmt.psm.parquet"
    rows = [
        ("P1", "SHAREDPEPK", 2, [8.0, 4.0, 8.0]),
        ("P1", "SHAREDPEPK", 3, [8.0, 4.0, 8.0]),
        ("P1", "MISSCASEPEPK", 2, [8.0, 0.0, 8.0]),
        ("P1", "MISSREFPEPK", 2, [0.0, 8.0, 8.0]),
        ("P2", "ANOTHERPEPK", 2, [4.0, 8.0, 8.0]),
        ("P2", "LASTPEPK", 2, [4.0, 8.0, 8.0]),
    ]
    labels = ["TMT126", "TMT127N", "TMT127C"]
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "run_file_name": "run1",
                    "sequence": peptide,
                    "charge": charge,
                    "pg_accessions": [protein],
                    "unique": True,
                    "intensities": [
                        {"label": label, "intensity": value}
                        for label, value in zip(labels, values)
                    ],
                }
                for protein, peptide, charge, values in rows
            ]
        ),
        parquet,
    )
    sdrf = tmp_path / "samples.tsv"
    pd.DataFrame(
        {
            "source name": ["p1_1", "p1_2", "p1_3"],
            "comment[data file]": ["run1.raw"] * 3,
            "comment[label]": labels,
        }
    ).to_csv(sdrf, sep="\t", index=False)
    return InputConfig(parquet=str(parquet), sdrf=str(sdrf))


@pytest.mark.parametrize(
    "entry_point",
    [lambda config: QuantificationPipeline(config).run_dataset(), run_pipeline],
)
def test_ratio_gate_counts_only_distinct_peptides_with_ratios_per_cell(
    ratio_input, entry_point
):
    config = PipelineConfig(
        ratio_input,
        filtering=FilterConfig(min_unique_peptides=2, remove_contaminants=False),
        quantification=QuantificationConfig(method="ratio"),
        irs=IRSConfig(reference_samples=["p1_1"]),
    )
    matrix = entry_point(config).proteins.set_index("ProteinName")
    expected = pd.DataFrame(
        {"p1_2": [np.nan, 1.0], "p1_3": [0.0, 1.0]}, index=matrix.index
    )
    assert matrix.index.tolist() == ["P1", "P2"]
    pd.testing.assert_frame_equal(matrix, expected, check_names=False)


@pytest.mark.parametrize("append", [False, True])
def test_anndata_log2_layer_preserves_ratio_values(tmp_path, monkeypatch, append):
    ad = pytest.importorskip("anndata")
    output = tmp_path / f"{tmp_path.name}.ae.h5ad"
    proteins = pd.DataFrame(
        {"ProteinName": ["P1", "P2", "P3"], "A": [-1.0, 0.0, np.nan]}
    )
    dataset = QpxDataset()
    dataset.proteins = proteins
    if append:
        adata = dataset.to_anndata()[:, [1, 0, 2]].copy()
        adata.write_h5ad(output)
    monkeypatch.setitem(
        sys.modules,
        "qpx",
        SimpleNamespace(
            Dataset=lambda path: SimpleNamespace(
                save_anndata=lambda adata, view: adata.write_h5ad(output)
            )
        ),
    )
    config = PipelineConfig(
        InputConfig(parquet="unused.parquet", qpx_dir=str(tmp_path)),
        quantification=QuantificationConfig(method="ratio"),
        output=OutputConfig(export_anndata=True),
    )
    _export_anndata(dataset, config)
    result = ad.read_h5ad(output)
    observed = pd.Series(result.layers["ratio_log2"][0], index=result.var_names)
    np.testing.assert_array_equal(observed[["P1", "P2", "P3"]], [-1.0, 0.0, np.nan])


def test_interactive_report_preserves_log2_protein_values(tmp_path):
    pytest.importorskip("plotly")
    pytest.importorskip("matplotlib")
    proteins = pd.DataFrame({"ProteinName": ["P1"], "A1": [-2.0], "B1": [0.0]})
    results = pd.DataFrame(
        {
            "ProteinName": ["P1"],
            "pvalue": [0.01],
            "adj_pvalue": [0.01],
            "log2FC": [-2.0],
            "significance": ["DOWN"],
        }
    )
    sdrf = tmp_path / "samples.tsv"
    sdrf.write_text(
        "source name\tfactor value[condition]\nA1\tA\nB1\tB\n", encoding="utf-8"
    )
    html = tmp_path / "report.html"
    config = PipelineConfig(
        InputConfig(parquet="unused.parquet", sdrf=str(sdrf)),
        quantification=QuantificationConfig(method="abd"),
        de=DEConfig(contrasts=["A vs B"]),
        output=OutputConfig(interactive_report=True, report_output=str(html)),
    )
    PostprocessingStage(config).generate_interactive_report(
        proteins, {"A-B": {"df": results}}
    )
    contents = html.read_text(encoding="utf-8")
    decode = json.JSONDecoder().raw_decode
    intensities, _ = decode(contents.split("const intensityData = ", 1)[1])
    assert intensities == {"P1": {"A1": -2.0, "B1": 0.0}}
    traces, _ = decode(contents.split("Plotly.newPlot('ma-plot', ", 1)[1])
    assert [val for trace in traces for val in trace["x"]] == [-1.0]


def test_protein_plots_use_log2_values(tmp_path, monkeypatch):
    sns = pytest.importorskip("seaborn")
    from sklearn.decomposition import PCA

    values = pd.DataFrame(
        {"A1": [-2.0, -3.0], "A2": [0.0, -2.0], "B1": [-3.0, 0.0]},
        index=pd.Index(["P1", "P2"], name="ProteinName"),
    )
    results = pd.DataFrame(
        {
            "ProteinName": values.index,
            "adj_pvalue": [0.01, 0.02],
            "log2FC": [-2.0, 2.0],
        }
    )
    sdrf = tmp_path / "samples.tsv"
    pd.DataFrame(
        {"source name": values.columns, "factor value[condition]": ["A", "A", "B"]}
    ).to_csv(sdrf, sep="\t", index=False)

    clustermap = sns.clustermap
    pca_fit = PCA.fit_transform
    recorded = {}

    def record_heatmap(data, **kwargs):
        recorded["heatmap"] = data
        return clustermap(data, **kwargs)

    def record_pca(pca, data):
        recorded["pca"] = data
        return pca_fit(pca, data)

    monkeypatch.setattr(sns, "clustermap", record_heatmap)
    monkeypatch.setattr(PCA, "fit_transform", record_pca)
    config = PipelineConfig(
        InputConfig(parquet="unused.parquet", sdrf=str(sdrf)),
        quantification=QuantificationConfig(method="abd"),
        output=OutputConfig(plot_dir=str(tmp_path), plot_heatmap=True, plot_pca=True),
    )
    PostprocessingStage(config).generate_plots(
        values.reset_index(), {"A-B": {"df": results, "conditions": ("A", "B")}}
    )
    expected_heatmap = values.sub(values.mean(axis=1), axis=0).div(
        values.std(axis=1), axis=0
    )
    pd.testing.assert_frame_equal(recorded["heatmap"], expected_heatmap)
    pd.testing.assert_frame_equal(recorded["pca"], values.T)
