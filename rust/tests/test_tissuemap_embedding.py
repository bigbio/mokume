"""Regression tests for TissueMap embeddings and plots."""

import logging
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import mokume
from mokume.plotting.style import CONDITION_COLORS, category_colors

ad = pytest.importorskip("anndata")
plt = pytest.importorskip("matplotlib.pyplot")
FigureCanvasAgg = pytest.importorskip("matplotlib.backends.backend_agg").FigureCanvasAgg
Figure = pytest.importorskip("matplotlib.figure").Figure
Text = pytest.importorskip("matplotlib.text").Text
embedding = pytest.importorskip("mokume.tissuemap.embedding")
atlas = pytest.importorskip("mokume.tissuemap.plotting.atlas")
marker_plots = pytest.importorskip("mokume.tissuemap.plotting.markers")
specificity = pytest.importorskip("mokume.tissuemap.plotting.specificity")
tissue_specificity = pytest.importorskip("mokume.tissuemap.tissue_specificity")
_impute_for_pca = embedding._impute_for_pca
_draw_dendrogram_panel = atlas._draw_dendrogram_panel
_group_styles = atlas._group_styles
_label_groups = atlas._label_groups
_name_cluster = atlas._name_cluster
plot_slide_atlas_dendrogram = atlas.plot_slide_atlas_dendrogram
_protein_label = marker_plots._protein_label
_significant_markers = marker_plots._significant_markers
plot_ts_distribution = specificity.plot_ts_distribution
_compute_ts_vectorized_mad = tissue_specificity._compute_ts_vectorized_mad


def test_tsne_module_import_does_not_load_optional_umap(tmp_path):
    """A broken optional UMAP install must not block the independent t-SNE path."""
    (tmp_path / "umap.py").write_text(
        "raise RuntimeError('UMAP should be loaded only when requested')\n",
        encoding="utf-8",
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        (str(tmp_path), str(Path(mokume.__file__).resolve().parents[1]))
    )
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import mokume.tissuemap.embedding; "
            "assert 'umap' not in sys.modules",
        ],
        capture_output=True,
        check=False,
        env=env,
        text=True,
    )

    assert result.returncode == 0, result.stderr


def test_embedding_mindet_uses_each_samples_protein_distribution():
    """Embedding adapts its sample-by-protein matrix to the imputer contract."""
    matrix = np.array(
        [
            [-10.0, 0.0, 10.0, np.nan],
            [2.0, np.nan, 100.0, 102.0],
            [np.nan, 30.0, 1000.0, 100.0],
        ]
    )

    result, _ = _impute_for_pca(matrix, "mindet", n_neighbors=2)

    missing = np.isnan(matrix)
    np.testing.assert_array_equal(result[~missing], matrix[~missing])
    np.testing.assert_allclose(result[missing], np.nanquantile(matrix, 0.01, axis=1))


def test_embedding_places_a_sample_without_observed_values_at_the_mean():
    """An all-missing sample cannot be imputed; PCA still gets a finite matrix."""
    matrix = np.array(
        [
            [1.0, 2.0, 3.0],
            [2.0, np.nan, 4.0],
            [np.nan, np.nan, np.nan],
            [3.0, 4.0, 5.0],
            [2.5, 3.0, 3.5],
        ]
    )

    for method in ("mindet", "impseq", "knn"):
        result, _ = _impute_for_pca(matrix, method, n_neighbors=2)

        assert np.isfinite(result).all(), method
        np.testing.assert_allclose(
            result[2], np.delete(result, 2, axis=0).mean(axis=0), rtol=1e-6
        )


@pytest.mark.parametrize("method", ["impseq", "seqknn"])
def test_embedding_takes_the_protein_mean_without_complete_proteins(method):
    """impseq and seqknn need complete proteins; a sparse matrix still embeds."""
    matrix = np.random.default_rng(0).normal(20.0, 2.0, (10, 12))
    for protein in range(12):
        matrix[protein % 10, protein] = np.nan

    result, _ = _impute_for_pca(matrix, method, n_neighbors=3)

    missing = np.isnan(matrix)
    np.testing.assert_allclose(result[~missing], matrix[~missing], rtol=1e-6)
    protein_mean = np.broadcast_to(np.nanmean(matrix, axis=0), matrix.shape)
    np.testing.assert_allclose(result[missing], protein_mean[missing], rtol=1e-6)


def test_embedding_keeps_all_missing_protein_or_matrix_finite():
    """All-NaN protein columns and all-NaN matrices fall back to zero without NaN."""
    matrix = np.array(
        [
            [1.0, np.nan, np.nan],
            [np.nan, 2.0, np.nan],
            [3.0, np.nan, np.nan],
        ]
    )

    result, _ = _impute_for_pca(matrix, "impseq", n_neighbors=2)
    assert np.isfinite(result).all()
    np.testing.assert_array_equal(result[:, 2], 0.0)
    np.testing.assert_allclose(result[1, 0], 2.0, rtol=1e-6)
    np.testing.assert_allclose(result[:, 1], 2.0, rtol=1e-6)

    empty = np.full((3, 2), np.nan)
    empty_result, summary = _impute_for_pca(empty, "mindet", n_neighbors=2)
    assert np.isfinite(empty_result).all()
    np.testing.assert_array_equal(empty_result, 0.0)
    assert summary["zero_filled"] == empty.size
    assert summary["mean_filled"] == 0


def test_pure_mad_pi_uses_observed_values_as_denominator():
    """Missing values are not counted as population-model outliers."""
    matrix = np.array([[0.0], [1.0], [2.0], [np.nan], [np.nan]])

    _scores, params = _compute_ts_vectorized_mad(
        matrix,
        np.array(["A", "A", "A", "B", "B"]),
        ["A", "B"],
        sigma_floor=0.01,
    )

    assert params[0].pi == pytest.approx(1.0)


def test_marker_display_requires_effect_and_adjusted_significance():
    """Top-ranked non-significant proteins are not labelled as markers."""
    result = pd.DataFrame(
        {
            "names": ["kept", "weak_fdr", "weak_effect"],
            "pvals_adj": [0.01, 0.1, 0.01],
            "logfoldchanges": [0.6, 1.0, 0.2],
        }
    )

    assert _significant_markers(result)["names"].tolist() == ["kept"]


def test_atlas_dendrogram_skips_single_tissue(tmp_path, caplog):
    """A single-tissue dataset has no meaningful dendrogram to plot."""
    adata = SimpleNamespace(
        obsm={"X_tsne": np.array([[0.0, 0.0], [1.0, 1.0]])},
        obs=pd.DataFrame({"tissue": ["liver", "liver"]}),
    )

    with caplog.at_level(logging.WARNING):
        plot_slide_atlas_dendrogram(adata, tmp_path)

    assert "requires at least two tissues" in caplog.text
    assert not any(tmp_path.iterdir())


def test_atlas_stores_each_tissues_group_color(tmp_path, monkeypatch):
    """Marker plots color tissue labels with the group colors the atlas stores."""
    rng = np.random.default_rng(0)
    tissues = ["brain", "brain", "lung", "lung", "skin", "skin"]
    adata = ad.AnnData(
        rng.normal(size=(6, 4)),
        obs=pd.DataFrame({"tissue": tissues}, index=[f"s{i}" for i in range(6)]),
    )
    adata.obsm["X_tsne"] = rng.normal(size=(6, 2))
    monkeypatch.setattr(Figure, "savefig", lambda *_args, **_kwargs: None)

    plot_slide_atlas_dendrogram(adata, tmp_path)

    colors = adata.uns["tissue_colors"]
    assert set(colors) == set(tissues)
    assert set(colors.values()) <= set(
        _group_styles(adata.uns["proteomic_groups"]).values()
    )


@pytest.mark.parametrize(
    ("members", "used", "expected"),
    [
        (["brain, cortex", "brain, cerebellum", "lung"], set(), "Brain"),
        (["brain, cortex", "lung"], set(), "Group 3"),
        (["brain, cortex", "brain, cerebellum"], {"Brain"}, "Group 3"),
    ],
)
def test_atlas_names_require_a_unique_strict_organ_majority(members, used, expected):
    """A minority family or a previously used organ name cannot name a group."""
    assert _name_cluster(members, 3, used) == expected


def test_atlas_groups_use_distinct_palette_colors():
    """Atlas and dendrogram groups share distinct colors beyond six."""
    small = _group_styles({f"Group {i}": [] for i in range(6)})
    large = _group_styles({f"Group {i}": [] for i in range(10)})

    assert tuple(small.values()) == CONDITION_COLORS
    assert len(set(large.values())) == 10
    assert tuple(large.values()) == category_colors(10)


@pytest.mark.parametrize(
    ("identifier", "label"),
    [
        ("sp|P12345|ABC_HUMAN", "ABC"),
        ("tr|A0A123|ABC_SUB_HUMAN", "ABC_SUB"),
        ("db|ACC|ENTRY", "db|ACC|ENTRY"),
        ("P12345", "P12345"),
        ("ABC_HUMAN", "ABC_HUMAN"),
    ],
)
def test_marker_labels_shorten_only_uniprot_entries(identifier, label):
    """Plain identifiers retain their original labels."""
    assert _protein_label(identifier) == label


def test_marker_tsne_shares_a_protein_relative_scale_without_changing_values(
    tmp_path, monkeypatch
):
    """Differently scaled proteins share one colorbar; missing samples stay missing."""
    matrix = np.array([[1, 100], [2, 200], [3, 300], [4, 400], [np.nan, np.nan]])
    adata = ad.AnnData(
        matrix.copy(),
        obs=pd.DataFrame({"tissue": ["a"] * 5}, index=list("abcde")),
        var=pd.DataFrame(index=["p1", "p2"]),
    )
    adata.obsm["X_tsne"] = np.arange(10).reshape(5, 2)
    adata.uns["tissue_markers"] = {}
    monkeypatch.setattr(
        marker_plots, "_select_showcase_markers", lambda *_: [("p1", "a"), ("p2", "a")]
    )
    figures = []
    monkeypatch.setattr(
        Figure, "savefig", lambda fig, *_args, **_kwargs: figures.append(fig)
    )

    marker_plots.plot_marker_tsne(adata, ["a"], tmp_path, save_pdf=False)

    fig = figures[0]
    visible = [ax for ax in fig.axes if ax.get_visible()]
    assert len(visible) == 3
    for ax in visible[:2]:
        detected = ax.collections[1]
        np.testing.assert_allclose(
            detected.get_array(), [0, 0.97 / 2.94, 1.97 / 2.94, 1]
        )
        assert detected.get_clim() == (0, 1)
    assert "within each protein" in visible[-1].get_ylabel()
    np.testing.assert_array_equal(adata.X, matrix)


@pytest.mark.parametrize("group_count", [10, 15])
def test_atlas_group_labels_stay_inside_axes_without_overlapping(group_count):
    """Labels near an embedding boundary must not cross the title or each other."""
    fig, (ax, _) = plt.subplots(1, 2, figsize=(8, 6))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    _label_groups(
        ax, {f"Group {i}": np.array([0.95, 0.95]) for i in range(group_count)}
    )
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounds = ax.get_window_extent()
    boxes = [Text.get_window_extent(text, renderer) for text in ax.texts]

    assert all(bounds.contains(*box.min) and bounds.contains(*box.max) for box in boxes)
    assert not any(a.overlaps(b) for i, a in enumerate(boxes) for b in boxes[i + 1 :])
    plt.close(fig)


def test_atlas_leaders_stay_off_other_labels():
    """A leader into a dense cloud must not run through another group's label."""
    cloud = np.random.default_rng(0).normal(size=(900, 2))
    central = cloud[np.linalg.norm(cloud, axis=1) < 1.5][:10]
    fig, ax = plt.subplots(figsize=(4.5, 3.6))
    ax.scatter(*cloud.T, s=12)
    ax.set(xlim=(-8, 8), ylim=(-8, 8))
    _label_groups(ax, {f"Group {i}": xy for i, xy in enumerate(central)})
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [Text.get_window_extent(text, renderer) for text in ax.texts]
    for text, box in zip(ax.texts, boxes):
        if not text.arrow_patch.get_visible():
            continue
        start = ax.transData.transform(text.xy)
        path = np.linspace(start, (box.min + box.max) / 2, 200)
        others = [other for other in boxes if other is not box]
        assert not any(other.count_contains(path) for other in others)
    plt.close(fig)


def test_dendrogram_group_markers_do_not_cover_leaf_labels():
    """Marker spacing in points must not depend on the dendrogram width."""
    fig, ax = plt.subplots(figsize=(10, 6))
    _draw_dendrogram_panel(
        ax,
        np.array([[0, 1, 1.0, 2]]),
        ["brain", "skin"],
        {"brain": "Group 1", "skin": "Group 1"},
        {"Group 1": CONDITION_COLORS[0]},
    )
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for label, marker in zip(ax.get_yticklabels(), ax.collections[1:]):
        center = marker.get_offset_transform().transform(marker.get_offsets())[0]
        radius = (np.sqrt(marker.get_sizes()[0]) + marker.get_linewidths()[0]) / 2
        assert label.get_window_extent(renderer).x1 < center[0] - radius * fig.dpi / 72
    plt.close(fig)


def _saved_sizes(monkeypatch):
    """Record each saved figure's size by output file name."""
    sizes = {}

    def savefig(figure, path, **_kwargs):
        sizes[Path(path).name] = tuple(figure.get_size_inches())

    monkeypatch.setattr(Figure, "savefig", savefig)
    return sizes


def test_ts_distribution_height_follows_the_bars_it_draws(tmp_path, monkeypatch):
    """The panel shows the top 25 tissues, so more tissues must not stretch it."""
    sizes = _saved_sizes(monkeypatch)
    tissues = [f"tissue {i}" for i in range(114)]
    ts_df = pd.DataFrame(
        {
            "max_ts": np.linspace(1, 8, 228),
            "max_tissue": tissues * 2,
            "enrichment_category": "tissue-specific",
        }
    )
    plot_ts_distribution(ts_df, tissues, tmp_path, save_pdf=False)
    assert sizes["ts_distribution.png"][1] == pytest.approx(25 * 0.14 + 1.4)


def test_marker_charts_grow_with_many_tissues(tmp_path, monkeypatch):
    """Heatmap columns and dot plot rows keep room for every tissue name."""
    rng = np.random.default_rng(0)
    tissue_count = 60
    tissues = [f"tissue {i:02d}" for i in range(tissue_count) for _ in range(6)]
    values = rng.normal(size=(len(tissues), 120)) + 10
    for index in range(tissue_count):
        values[index * 6 : index * 6 + 6, index] += 8
    adata = ad.AnnData(
        values.astype(np.float32),
        obs=pd.DataFrame(
            {"tissue": tissues}, index=[f"s{i}" for i in range(len(tissues))]
        ),
        var=pd.DataFrame(index=[f"P{i:03d}" for i in range(120)]),
    )
    marker_plots.compute_markers(adata)
    sizes = _saved_sizes(monkeypatch)
    order = sorted(set(tissues))
    marker_plots.plot_marker_heatmap(adata, order, tmp_path, save_pdf=False)
    marker_plots.plot_dotplot(adata, order, tmp_path)
    assert sizes["marker_heatmap.png"][0] == pytest.approx(tissue_count * 0.14 + 1.5)
    assert sizes["marker_dotplot.png"][1] == pytest.approx(tissue_count * 0.16 + 1.5)


def test_markers_rank_mindet_imputed_log2_matrix(monkeypatch):
    values = np.array(
        [[-4.0, np.nan, -2.0], [np.nan, 3.0, 5.0], [10.0, 8.0, np.nan], [4, 6, 8]],
        dtype=np.float32,
    )
    adata = ad.AnnData(
        values.copy(),
        obs=pd.DataFrame(
            {"tissue": ["brain", "brain", "lung", "lung"]},
            index=["S1", "S2", "S3", "S4"],
        ),
    )

    def rank_genes_groups(data, **options):
        expected = values.copy()
        expected[[0, 1, 2], [1, 0, 2]] = [-3.98, 3.02, 8.02]
        np.testing.assert_allclose(data.X, expected)
        data.uns[options["key_added"]] = {}

    monkeypatch.setattr(marker_plots.sc.tl, "rank_genes_groups", rank_genes_groups)
    marker_plots.compute_markers(adata)

    assert "tissue_markers" in adata.uns
    np.testing.assert_array_equal(adata.X, values)


@pytest.mark.parametrize(
    ("method", "expected"),
    [
        ("mindet", (1, 1, 0, "")),
        ("mindet", (13, 1, 12, "no observed values")),
        ("seqknn", (12, 0, 12, "complete protein rows")),
    ],
)
def test_embedding_reports_imputation_in_h5ad(tmp_path, monkeypatch, method, expected):
    missing, native, fallback, reason = expected
    monkeypatch.setattr(
        "sklearn.manifold.TSNE.fit_transform", lambda _self, features: features[:, :2]
    )
    matrix = np.arange(36, dtype=float).reshape(3, 12) / 4
    matrix[0, 0] = np.nan
    if missing == 13:
        matrix[2, :] = np.nan
    elif method == "seqknn":
        matrix[0, ::2] = np.nan
        matrix[1, 1::2] = np.nan
    adata = ad.AnnData(matrix, layers={"log2_corrected": matrix})
    config = embedding.EmbeddingConfig(
        imputation_method=method, max_nan_frac_for_pca=0.9
    )
    output = tmp_path / "embedded.h5ad"
    embedding.embed(adata, config, n_jobs=1).write_h5ad(output)

    summary = ad.read_h5ad(output).uns["embedding_metrics"]["imputation"]
    assert summary["requested_method"] == method
    assert list(summary["actual_methods"]) == (
        [method, "protein_mean"]
        if native and fallback
        else [method]
        if native
        else ["protein_mean"]
    )
    assert summary["initial_missing"] == missing
    assert summary["native_filled"] == native
    assert summary["mean_filled"] == fallback
    assert summary["remaining_missing"] == 0
    assert reason in summary["fallback_reason"]
    if not reason:
        assert not summary["fallback_reason"]


@pytest.mark.parametrize(
    ("method", "reason"),
    [
        ("impseq", "at least two complete protein rows"),
        ("minprob", "cannot estimate SD"),
        ("qrilc", "at least two observations"),
    ],
)
def test_known_imputation_data_shortage_reports_mean_fallback(method, reason):
    preprocessing = pytest.importorskip("mokume.tissuemap.preprocessing")
    values = np.array(
        [[1.0, np.nan, np.nan], [np.nan, 2.0, np.nan], [np.nan, np.nan, 3.0]]
    )

    filled, summary = preprocessing.impute_log2_intensities(values, method)

    np.testing.assert_array_equal(filled, np.tile([1.0, 2.0, 3.0], (3, 1)))
    assert summary["actual_methods"] == ["protein_mean"]
    assert summary["initial_missing"] == summary["mean_filled"] == 6
    assert summary["native_filled"] == summary["remaining_missing"] == 0
    assert reason in summary["fallback_reason"]


def test_embedding_propagates_unexpected_imputation_error(monkeypatch):
    preprocessing = pytest.importorskip("mokume.tissuemap.preprocessing")

    def fail(*_args, **_kwargs):
        raise RuntimeError("unexpected imputation failure")

    monkeypatch.setattr(preprocessing, "impute_matrix", fail)
    matrix = np.array([[1.0, np.nan], [3.0, 4.0]])
    with pytest.raises(RuntimeError, match="unexpected imputation failure"):
        _impute_for_pca(matrix, "seqknn", n_neighbors=2)
