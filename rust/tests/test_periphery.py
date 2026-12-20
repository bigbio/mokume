"""Periphery rendering tests: the folded ``mokume.plotting`` draws real files.

Skipped unless the ``analysis`` extra (matplotlib + pandas) is installed.
"""

import glob
import importlib
import json
import os
from types import SimpleNamespace

import pytest

import mokume

pytest.importorskip("matplotlib")
pd = pytest.importorskip("pandas")
np = pytest.importorskip("numpy")
plt = pytest.importorskip("matplotlib.pyplot")

profiles = pytest.importorskip("mokume.plotting.profile")
qc_diagnostics = pytest.importorskip("mokume.reports._qc_diagnostics")
diagnostics = pytest.importorskip("mokume.plotting.diagnostics")
ma_plots = pytest.importorskip("mokume.plotting.ma")
de_diagnostics = pytest.importorskip("mokume.commands._de_diagnostics")
distributions = pytest.importorskip("mokume.plotting.distributions")
style = pytest.importorskip("mokume.plotting.style")
plot_common = pytest.importorskip("mokume.plotting._common")
de_plots = pytest.importorskip("mokume.plotting.differential_expression")
qc_report = pytest.importorskip("mokume.reports.qc_report")
FigureCanvasAgg = pytest.importorskip("matplotlib.backends.backend_agg").FigureCanvasAgg
Figure = pytest.importorskip("matplotlib.figure").Figure
Text = pytest.importorskip("matplotlib.text").Text

DATA = os.path.join(os.path.dirname(__file__), "data")


def test_peptides2protein_qc_writes_pdf(tmp_path):
    pdf = tmp_path / "qc.pdf"
    mokume.peptides2protein_qc(
        protein_table=os.path.join(DATA, "proteins_qc.tsv"),
        qc_report=str(pdf),
        plot_column="PiBAQ",
    )
    assert pdf.exists()
    assert pdf.stat().st_size > 0


def test_de_plots_writes_volcano_png(tmp_path):
    de = pd.read_csv(os.path.join(DATA, "de.csv"))
    de["pvalue"] = [0.0001, 0.0002, 0.1, 0.8]
    de_csv = tmp_path / "de.csv"
    de.to_csv(de_csv, index=False)
    plot_dir = tmp_path / "plots"
    mokume.de_plots(
        [
            "--protein-matrix",
            os.path.join(DATA, "proteins_matrix.csv"),
            "--outdir",
            str(plot_dir),
            "--volcano",
            "--contrast",
            "c1",
            "CondA",
            "CondB",
            str(de_csv),
        ]
    )
    assert glob.glob(str(plot_dir / "*.png"))


def test_static_plot_restores_defaults_and_exports_editable_pdf(tmp_path, caplog):
    """Static exports scope typography, preserve caller fonts and avoid Type 3."""
    plotting = importlib.import_module("mokume.plotting.differential_expression")
    de = pd.read_csv(os.path.join(DATA, "de.csv"))
    de["pvalue"] = [0.0001, 0.0002, 0.1, 0.8]
    output = tmp_path / "volcano.pdf"
    with plt.rc_context(
        {"font.family": ["DejaVu Sans"], "axes.grid": True, "pdf.fonttype": 3}
    ):
        before = dict(plt.rcParams)
        figure = plotting.plot_volcano(de, output_file=str(output))
        assert dict(plt.rcParams) == before
    axis = figure.axes[0]
    assert axis.title.get_fontsize() == 11
    assert axis.title.get_fontweight() == "normal"
    assert axis.xaxis.label.get_fontsize() == 10
    assert "DejaVu Sans" in axis.title.get_fontfamily()
    assert not any(line.get_visible() for line in axis.get_xgridlines())
    assert not any(line.get_visible() for line in axis.get_ygridlines())
    assert axis.collections[0].get_rasterized()
    assert b"/Subtype /Type3" not in output.read_bytes()
    assert b"/FontFile2" in output.read_bytes()
    assert "findfont: Font family" not in caplog.text


def test_de_plots_preserves_tiny_kernel_pvalues(tmp_path, monkeypatch):
    de_csv = tmp_path / "de.csv"
    de_csv.write_text(
        "ProteinName,log2FC,adj_pvalue,significance\n"
        "P1,1.0,0.00000000000000000000000000009010904590617499,UP\n",
        encoding="utf-8",
    )
    observed = {}

    def capture_volcano(de_results, **_kwargs):
        observed["adj_pvalue"] = de_results.loc[0, "adj_pvalue"]

    plotting = importlib.import_module("mokume.plotting.differential_expression")
    monkeypatch.setattr(plotting, "plot_volcano", capture_volcano)

    de_plots = importlib.import_module("mokume.commands.de_plots")
    assert (
        de_plots.main(
            [
                "--protein-matrix",
                os.path.join(DATA, "proteins_matrix.csv"),
                "--outdir",
                str(tmp_path / "plots"),
                "--volcano",
                "--contrast",
                "c1",
                "CondA",
                "CondB",
                str(de_csv),
            ]
        )
        == 0
    )
    assert observed["adj_pvalue"] > 0.0
    assert observed["adj_pvalue"] == pytest.approx(
        9.010904590617499e-29, rel=1e-15, abs=0.0
    )


def test_volcano_height_and_guide_use_raw_pvalues(tmp_path):
    """The adjusted-p cutoff includes small-FC proteins when placing the guide."""
    plotting = importlib.import_module("mokume.plotting.differential_expression")
    report = pytest.importorskip("mokume.reports.interactive")
    de = pd.DataFrame(
        {
            "ProteinName": ["P1", "P2", "P3"],
            "log2FC": [2.0, 0.1, -2.0],
            "pvalue": [0.001, 0.007, 0.03],
            "adj_pvalue": [0.01, 0.04, 0.2],
            "significance": ["UP", "Unchanged", "Unchanged"],
        }
    )
    for threshold, expected in [(0.05, -np.log10(0.007)), (0.001, None)]:
        figure = plotting.plot_volcano(de, fdr_threshold=threshold)
        axis = figure.axes[0]
        np.testing.assert_allclose(
            axis.collections[0].get_offsets()[:, 1], -np.log10(de["pvalue"])
        )
        guides = [line for line in axis.lines if list(line.get_xdata()) == [0, 1]]
        output = tmp_path / "report.html"
        report.generate_de_report(
            de,
            pd.DataFrame({"ProteinName": ["P1"], "S1": [10]}),
            {"S1": "A"},
            str(output),
            fdr_threshold=threshold,
        )
        arguments = output.read_text(encoding="utf-8").split(
            "Plotly.newPlot('volcano-plot', "
        )[1]
        _, layout = json.loads("[" + arguments.split(", plotConfig)")[0] + "]")
        shapes = [shape for shape in layout["shapes"] if shape.get("xref") == "paper"]
        if expected is None:
            assert not guides and not shapes
        else:
            assert guides[0].get_ydata()[0] == pytest.approx(expected)
            assert shapes[0]["y0"] == pytest.approx(expected)
        plt.close(figure)


def test_de_heatmap_selects_adjusted_p_before_absolute_fold_change(
    tmp_path, monkeypatch
):
    """Large fold changes cannot displace stronger adjusted-p evidence."""
    de_plots = importlib.import_module("mokume.commands.de_plots")
    de = pd.DataFrame({"ProteinName": [f"P{i}" for i in range(53)], "log2FC": 1.0})
    de["adj_pvalue"] = np.linspace(0.002, 0.007, 53)
    de.loc[:2] = [
        ["large_fc", 100, 0.04],
        ["tie_low", 1, 0.001],
        ["tie_high", -2, 0.001],
    ]
    de_csv = tmp_path / "de.csv"
    de.to_csv(de_csv, index=False)
    matrix = pd.DataFrame({"ProteinName": de["ProteinName"], "S1": 1, "S2": 2, "S3": 3})
    protein_csv = tmp_path / "proteins.csv"
    matrix.to_csv(protein_csv, index=False)
    sdrf = tmp_path / "samples.sdrf.tsv"
    sdrf.write_text("source name\tfactor value[condition]\nS1\tA\nS2\tB\nS3\tC\n")
    observed = {}

    def capture_heatmap(frame, mapping, **kwargs):
        observed.update(frame=frame, mapping=mapping, **kwargs)

    plotting = importlib.import_module("mokume.plotting.differential_expression")
    monkeypatch.setattr(plotting, "plot_heatmap", capture_heatmap)
    assert (
        de_plots.main(
            [
                "-p",
                str(protein_csv),
                "-o",
                str(tmp_path),
                "-s",
                str(sdrf),
                "--heatmap",
                "--contrast",
                "A-B",
                "A",
                "B",
                str(de_csv),
            ]
        )
        == 0
    )
    assert observed["proteins"] == [
        "tie_high",
        "tie_low",
        *[f"P{i}" for i in range(3, 51)],
    ]
    assert list(observed["frame"].columns) == ["ProteinName", "S1", "S2"]
    assert observed["mapping"] == {"S1": "A", "S2": "B"}


def _log2_inputs(tmp_path):
    """A log2 matrix (negative and zero cells), one DE table and an SDRF."""
    proteins = tmp_path / "proteins.csv"
    pd.DataFrame({"ProteinName": ["P1"], "A1": [-2.0], "B1": [0.0]}).to_csv(
        proteins, index=False
    )
    de_csv = tmp_path / "de.csv"
    pd.DataFrame(
        {
            "ProteinName": ["P1"],
            "pvalue": [0.01],
            "adj_pvalue": [0.01],
            "log2FC": [-2.0],
            "significance": ["DOWN"],
        }
    ).to_csv(de_csv, index=False)
    sdrf = tmp_path / "samples.sdrf.tsv"
    sdrf.write_text("source name\tfactor value[condition]\nA1\tA\nB1\tB\n")
    return str(proteins), str(de_csv), str(sdrf)


def test_interactive_report_log2_flag_keeps_matrix_values(tmp_path):
    """Ratio and abd matrices are log2 already; --log2 must not transform them again."""
    pytest.importorskip("plotly")
    report = importlib.import_module("mokume.commands.interactive_report")
    proteins, de_csv, sdrf = _log2_inputs(tmp_path)
    html = tmp_path / "report.html"
    argv = ["-p", proteins, "-s", sdrf, "-o", str(html), "--log2"]
    assert report.main([*argv, "--contrast", "A-B", "A", "B", de_csv]) == 0
    contents = html.read_text(encoding="utf-8")
    intensities, _ = json.JSONDecoder().raw_decode(
        contents.split("const intensityData = ", 1)[1]
    )
    assert intensities == {"P1": {"A1": -2.0, "B1": 0.0}}
    traces, _ = json.JSONDecoder().raw_decode(
        contents.split("Plotly.newPlot('ma-plot', ", 1)[1]
    )
    assert [value for trace in traces for value in trace["x"]] == [-1.0]


@pytest.mark.parametrize("log2", [False, True])
def test_de_plots_pass_the_log2_flag_to_matrix_plots(tmp_path, monkeypatch, log2):
    """Heatmap, PCA and MA read the matrix on the scale --log2 declares."""
    de_plots = importlib.import_module("mokume.commands.de_plots")
    plotting = importlib.import_module("mokume.plotting.differential_expression")
    seen = {}

    def capture(name):
        return lambda *args, **kwargs: seen.update({name: kwargs["is_log2"]})

    def capture_ma(de, protein_df, conditions, mapping, *, is_log2=False):
        seen["ma"] = is_log2
        return pd.Series(0.0, index=de.index)

    monkeypatch.setattr(plotting, "plot_heatmap", capture("heatmap"))
    monkeypatch.setattr(plotting, "plot_pca_conditions", capture("pca"))
    monkeypatch.setattr(ma_plots, "ma_values", capture_ma)
    proteins, de_csv, sdrf = _log2_inputs(tmp_path)
    flag = ["--log2"] if log2 else []
    contrast = ["--contrast", "A-B", "A", "B", de_csv]
    plots = ["-p", proteins, "-o", str(tmp_path), "-s", sdrf, "--heatmap", "--ma"]
    assert de_plots.main([*plots, *flag, *contrast]) == 0
    pca = ["-p", proteins, "-s", sdrf, "-o", str(tmp_path / "pca.png"), *flag]
    assert de_plots.main(pca, mode="pca") == 0
    assert seen == {"heatmap": log2, "pca": log2, "ma": log2}


@pytest.mark.parametrize("with_metadata", [False, True])
def test_peptide_profile_conditions_come_from_sdrf(tmp_path, with_metadata):
    """Four-column exports and stale six-column metadata use the same SDRF order."""
    frame = pd.DataFrame(
        {
            "ProteinName": ["P1"] * 3,
            "PeptideCanonical": ["PEPTIDE"] * 3,
            "SampleID": ["S1", "S2", "S3"],
            "NormIntensity": [8, 16, 32],
        }
    )
    if with_metadata:
        frame = frame.assign(BioReplicate=1, Condition="wrong")
    path = tmp_path / "peptides.csv"
    frame.to_csv(path, index=False)
    values = profiles.peptide_matrix(path, {"S1": "B", "S2": "A"})
    assert list(values.columns) == ["S2", "S1"]
    np.testing.assert_array_equal(values.loc[("P1", "PEPTIDE")], [4, 3])


def test_qc_imputation_mask_and_completeness_counts():
    """Only newly observed cells are imputed; complete and all-missing rows count."""
    before = pd.DataFrame(
        [[1, np.nan, 3], [4, 5, 6], [np.nan] * 3], index=["P1", "P2", "P3"]
    )
    after = before.copy()
    after.loc["P1", 1] = 2
    observed, filled = qc_diagnostics.imputation_values(before, after.iloc[::-1])
    np.testing.assert_array_equal(np.sort(observed), [1, 3, 4, 5, 6])
    np.testing.assert_array_equal(filled, [2])
    assert qc_diagnostics.completeness_counts(before).to_dict() == {
        0: 1,
        1: 0,
        2: 1,
        3: 1,
    }


def test_upset_counts_exclusive_intersections():
    """A protein belongs to exactly one observed membership pattern."""
    counts = diagnostics.upset_counts(
        {"A": {"p1", "p2", "p3"}, "B": {"p2", "p3", "p4"}, "C": {"p3"}}
    )
    assert counts == {("A",): 1, ("A", "B"): 1, ("A", "B", "C"): 1, ("B",): 1}


def test_protein_groups_and_expected_ratio_references(tmp_path):
    """Read composition groups and reject unknown expected-ratio references."""
    path = tmp_path / "groups.tsv"
    path.write_text("ProteinName\tgroup\nP1\thuman\nP2\tyeast\n")
    groups = ma_plots.read_protein_groups(path)
    assert groups.to_dict() == {"P1": "human", "P2": "yeast"}
    args = SimpleNamespace(
        contrast=[("B-A", "B", "A", "de.csv")], expected_log2fc=[("B-A", "yeast", "1")]
    )
    assert de_diagnostics.expected_ratios(args, groups) == {"B-A": {"yeast": 1.0}}
    for key, group in [("missing", "yeast"), ("B-A", "missing")]:
        args.expected_log2fc = [(key, group, "1")]
        with pytest.raises(ValueError, match="unknown"):
            de_diagnostics.expected_ratios(args, groups)


def test_distribution_order_and_large_condition_palette():
    """Sort samples within conditions and extend the palette past six."""
    frame = pd.DataFrame(
        {
            "SampleID": ["S1", "S3", "S2"] * 2,
            "Condition": ["B", "A", "A"] * 2,
            "PiBAQ": [1, 2, 3, 4, 5, 6],
        }
    )
    figure = distributions.plot_box_plot(frame, "PiBAQ", "SampleID")
    assert [tick.get_text() for tick in figure.axes[0].get_xticklabels()] == [
        "S2",
        "S3",
        "S1",
    ]
    plt.close(figure)
    frame = pd.DataFrame(
        {
            "SampleID": [f"S{i}" for i in range(7)],
            "Condition": [f"C{i}" for i in range(7)],
            "PiBAQ": 1,
        }
    )
    _, colors, palette = distributions.distribution_groups(frame, "SampleID")
    assert tuple(palette.values()) == style.category_colors(7)
    assert len(set(colors.values())) == 7


def test_category_label_leaders_stay_off_other_labels():
    """Omittable labels must not send a leader through another label."""
    rng = np.random.default_rng(0)
    centers = rng.uniform(-6, 6, (40, 2))
    cloud = np.vstack(
        [center + rng.normal(scale=0.2, size=(5, 2)) for center in centers]
    )
    fig, ax = plt.subplots(figsize=(6.4, 4.5))
    ax.scatter(*cloud.T, s=12)
    ax.set(xlim=(-8, 8), ylim=(-8, 8))
    anchors = {f"Category name {i}": xy for i, xy in enumerate(centers)}
    plot_common.place_labels(ax, {}, optional=anchors, fit="near")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [Text.get_window_extent(text, renderer) for text in ax.texts]
    assert any(text.arrow_patch.get_visible() for text in ax.texts)
    for text, box in zip(ax.texts, boxes):
        if not text.arrow_patch.get_visible():
            continue
        start = ax.transData.transform(text.xy)
        path = np.linspace(start, (box.min + box.max) / 2, 200)
        others = [other for other in boxes if other is not box]
        assert not any(other.count_contains(path) for other in others)
    plt.close(fig)


@pytest.mark.parametrize("condition_count", [40, 120])
def test_pca_supports_many_conditions_and_category_labels(tmp_path, condition_count):
    """Category labels that do not fit are omitted; the legend keeps every category."""
    rng = np.random.default_rng(42)
    samples = [f"S{i}" for i in range(condition_count * 2)]
    frame = pd.DataFrame(
        np.exp2(rng.normal(20, 1, (40, len(samples)))), columns=samples
    )
    frame.insert(0, "ProteinName", [f"P{i}" for i in range(40)])
    conditions = {sample: f"C{i // 2:02}" for i, sample in enumerate(samples)}
    output = tmp_path / "pca.png"

    fig = de_plots.plot_pca_conditions(frame, conditions, output_file=output)

    assert output.is_file()
    assert len(fig.legends[0].get_texts()) == condition_count
    assert {text.get_text() for text in fig.axes[0].texts} <= set(conditions.values())
    # Saving closes the figure, and closing can detach its Agg canvas.
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    renderer = canvas.get_renderer()
    boxes = [Text.get_window_extent(text, renderer) for text in fig.axes[0].texts]
    assert boxes
    assert not any(a.overlaps(b) for i, a in enumerate(boxes) for b in boxes[i + 1 :])
    axes_size = fig.axes[0].get_window_extent().size / fig.dpi
    np.testing.assert_allclose(axes_size, [6.4, 4.5])
    plt.close(fig)


def test_volcano_supports_fifteen_highlighted_proteins(tmp_path):
    """Highlight labels do not depend on a figure-level category legend."""
    rng = np.random.default_rng(42)
    frame = pd.DataFrame(
        {
            "ProteinName": [f"P{i:04}" for i in range(500)],
            "log2FC": rng.normal(size=500),
            "pvalue": rng.uniform(0.001, 1, 500),
            "adj_pvalue": 1.0,
            "significance": "Unchanged",
        }
    )
    output = tmp_path / "volcano.png"

    fig = de_plots.plot_volcano(
        frame,
        highlight_genes=frame["ProteinName"].iloc[:15].tolist(),
        output_file=output,
    )

    assert output.is_file()
    assert len(fig.axes[0].texts) == 15
    plt.close(fig)


@pytest.mark.parametrize("annotated", [False, True])
def test_qc_peptide_diagnostics_support_more_than_six_conditions(tmp_path, annotated):
    """Peptide boxes and report scripts must use cycling category styles."""
    rng = np.random.default_rng(42)
    samples = [f"S{i}" for i in range(16)]
    frame = pd.DataFrame(np.exp2(rng.normal(20, 1, (12, 16))), columns=samples)
    frame.insert(0, "ProteinName", [f"P{i}" for i in range(12)])
    if annotated:
        frame.insert(1, "Gene", [f"gene{i}" for i in range(12)])
    conditions = {sample: f"C{i // 2}" for i, sample in enumerate(samples)}
    peptides = pd.DataFrame(
        {
            "ProteinName": "P0",
            "PeptideCanonical": "PEPTIDE",
            "SampleID": samples,
            "NormIntensity": np.arange(16) + 100,
        }
    )
    output = tmp_path / "qc.html"

    qc_report.generate_qc_report(
        frame,
        conditions,
        output_html=output,
        peptides=peptides,
        unnormalized_peptides=peptides,
    )

    report = output.read_text(encoding="utf-8")
    assert "normalization-plot" in report
    assert "const condColors = {" in report
    assert "styleIndices" not in report
    assert "shapeByPlex" not in report


def test_volcano_highlights_full_uniprot_id_literally(tmp_path):
    """UniProt separators must not expand one highlight to every database row."""
    frame = pd.DataFrame(
        {
            "ProteinName": ["sp|P02768|ALBU_HUMAN", "sp|OTHER|OTHER_HUMAN"],
            "log2FC": [2.0, -1.0],
            "pvalue": [0.001, 0.2],
            "adj_pvalue": [0.002, 0.2],
            "significance": ["UP", "Unchanged"],
        }
    )
    figure = de_plots.plot_volcano(
        frame,
        highlight_genes=["sp|P02768|ALBU_HUMAN"],
        output_file=tmp_path / "volcano.png",
    )
    assert [text.get_text() for text in figure.axes[0].texts] == [
        "sp|P02768|ALBU_HUMAN"
    ]
    plt.close(figure)


@pytest.mark.parametrize("violin", [False, True])
@pytest.mark.parametrize("empty", [False, True])
def test_box_plot_skips_samples_without_valid_values(violin, empty):
    """Empty samples and empty tables retain valid box and violin figures."""
    frame = pd.DataFrame(
        {
            "SampleID": pd.Categorical(
                ["a", "a", "b", "b", "c", "c"], categories=["a", "b", "c", "unused"]
            ),
            "value": [1.0, 2.0, 0.0, np.nan, np.inf, -np.inf],
        }
    )
    if empty:
        frame = frame.iloc[:0]
    figure = distributions.plot_box_plot(
        frame, "value", "SampleID", violin=violin, log2=True
    )
    assert [tick.get_text() for tick in figure.axes[0].get_xticklabels()] == (
        [] if empty else ["a"]
    )
    plt.close(figure)


def test_ma_retains_unassigned_proteins_and_neutral_draw_order(tmp_path):
    """Incomplete mappings retain proteins; duplicated mapping keys fail clearly."""
    de = pd.DataFrame(
        {
            "ProteinName": ["P1", "P2"],
            "log2FC": [1, 0],
            "significance": ["UP", "Unchanged"],
        }
    )
    path = tmp_path / "groups.tsv"
    path.write_text("ProteinName\tgroup\nP1\tspike\n", encoding="utf-8")
    labels, names = ma_plots._group_labels(de, ma_plots.read_protein_groups(path))
    assert labels.tolist() == ["spike", "Unassigned"]
    assert names == ["spike"]
    assert ma_plots._group_labels(de, None)[1] == ["Unchanged", "UP"]
    matrix = pd.DataFrame(
        {"ProteinName": ["P1", "P2"], "Gene": ["a", "b"], "s1": [4, 8], "s2": [8, 16]}
    )
    ma_plots.plot_ma(
        de,
        matrix,
        {"s1": "A", "s2": "B"},
        tmp_path / "ma.png",
        {
            "conditions": ["A", "B"],
            "groups": ma_plots.read_protein_groups(path),
            "log2fc": 0.5,
            "title": "MA",
        },
    )
    assert (tmp_path / "ma.png").is_file()
    path.write_text("ProteinName\tgroup\nP1\ta\nP1\tb\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unique ProteinName"):
        ma_plots.read_protein_groups(path)


def test_category_palette_extends_with_unique_stable_prefixes():
    """The six seeds remain fixed while larger palettes extend deterministically."""
    assert style.category_colors(6) == style.CONDITION_COLORS
    colors = style.category_colors(40)
    assert len(colors) == len(set(colors)) == 40
    assert colors[:6] == style.CONDITION_COLORS
    assert colors[:20] == style.category_colors(20)


@pytest.mark.parametrize("category_count", [20, 400])
def test_bottom_legend_stays_below_the_axis_title(category_count):
    """A legend's height grows the canvas without pushing it into the axis title."""
    fig, ax = plt.subplots(figsize=(3.5, 3))
    ax.set_xlabel("PC1")
    for index in range(category_count):
        ax.plot([], [], "o", label=f"Category {index}")

    plot_common.bottom_legend(ax)

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    legend = fig.legends[0].get_window_extent(renderer)
    assert legend.y1 < ax.xaxis.label.get_window_extent(renderer).y0
    assert legend.y0 >= 0
    plt.close(fig)


@pytest.mark.parametrize(
    ("sample_count", "condition_count", "line_count"),
    [(12, 3, 2), (60, 3, 2), (60, 20, 0)],
)
def test_profile_thins_out_many_samples(
    tmp_path, monkeypatch, sample_count, condition_count, line_count
):
    """Many samples get dots without lines, many conditions no separators."""
    samples = [f"S{index}" for index in range(sample_count)]
    proteins = (
        pd.DataFrame(np.full((1, sample_count), 1024.0), columns=samples, index=["P1"])
        .rename_axis("ProteinName")
        .reset_index()
    )
    peptides = pd.DataFrame(
        {
            "ProteinName": "P1",
            "PeptideCanonical": "PEPTIDE",
            "SampleID": samples,
            "NormIntensity": 512.0,
        }
    )
    conditions = {
        sample: f"C{index % condition_count}" for index, sample in enumerate(samples)
    }
    plotted = []
    monkeypatch.setattr(
        plt.Figure, "savefig", lambda fig, *_, **__: plotted.append(fig)
    )

    profiles.plot_profile(
        proteins, peptides, conditions, [("P1", tmp_path / "profile.png")]
    )

    ax = plotted[0].axes[0]
    separators = [line for line in ax.get_lines() if len(set(line.get_xdata())) == 1]
    data = [line for line in ax.get_lines() if line not in separators]
    assert len(separators) == line_count
    assert all((line.get_linestyle() == "None") == (sample_count > 40) for line in data)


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
    matrix = tmp_path / "proteins.csv"
    values.reset_index().to_csv(matrix, index=False)
    contrast = tmp_path / "results.csv"
    results.to_csv(contrast, index=False)
    command = importlib.import_module("mokume.commands.de_plots")
    inputs = ["-p", str(matrix), "-s", str(sdrf), "--log2"]
    assert (
        command.main(
            [
                *inputs,
                "-o",
                str(tmp_path),
                "--heatmap",
                "--contrast",
                "A-B",
                "A",
                "B",
                str(contrast),
            ]
        )
        == 0
    )
    assert command.main([*inputs, "-o", str(tmp_path / "pca.png")], mode="pca") == 0
    expected_heatmap = values.sub(values.mean(axis=1), axis=0).div(
        values.std(axis=1), axis=0
    )
    pd.testing.assert_frame_equal(recorded["heatmap"], expected_heatmap)
    pd.testing.assert_frame_equal(recorded["pca"], values.T)


def test_qc_report_csv_matches_literal_protein_ids(tmp_path, monkeypatch):
    matrix = tmp_path / "matrix.csv"
    matrix.write_text("ProteinName,S1,S2\n001,4,NA\nNA,8,16\n", encoding="utf-8")
    de = tmp_path / "de.csv"
    de.write_text(
        "log2FC,ProteinName,adj_pvalue\n1,001,NA\n2,NA,0.02\n", encoding="utf-8"
    )

    def capture(frame, _conditions, *, de_results, **_):
        assert frame["ProteinName"].tolist() == ["001", "NA"]
        assert de_results["ProteinName"].tolist() == ["001", "NA"]
        assert np.isnan(frame.loc[0, "S2"])
        assert np.isnan(de_results.loc[0, "adj_pvalue"])

    report = importlib.import_module("mokume.reports.qc_report")
    monkeypatch.setattr(report, "generate_qc_report", capture)
    mokume.qc_report(matrix, de_results=de)


def test_profile_log2_flag_preserves_protein_values_and_peptide_scale(
    tmp_path, monkeypatch
):
    matrix, _, sdrf = _log2_inputs(tmp_path)
    peptides = tmp_path / "peptides.csv"
    peptides.write_text(
        "ProteinName,PeptideCanonical,SampleID,NormIntensity\n"
        "P1,PEPTIDE,A1,4\nP1,PEPTIDE,B1,16\n",
        encoding="utf-8",
    )
    plotted = []
    monkeypatch.setattr(
        plt.Figure, "savefig", lambda fig, *_, **__: plotted.append(fig)
    )
    command = importlib.import_module("mokume.commands.profile")
    assert (
        command.main(
            [
                "-p",
                matrix,
                "-s",
                sdrf,
                "-o",
                str(tmp_path),
                "--peptides",
                str(peptides),
                "--protein",
                "P1",
                "--log2",
            ]
        )
        == 0
    )

    ax = plotted[0].axes[0]
    lines = [line.get_ydata() for line in ax.lines if len(set(line.get_xdata())) > 1]
    assert any(np.array_equal(line, [-2.0, 0.0]) for line in lines)
    assert any(np.array_equal(line, [2.0, 4.0]) for line in lines)
    assert "compare" in " ".join(text.get_text() for text in plotted[0].texts)


def test_peptide_profile_reads_text_protein_and_sample_ids(tmp_path):
    path = tmp_path / "peptides.csv"
    path.write_text(
        "ProteinName,PeptideCanonical,SampleID,NormIntensity\n"
        "001,PEPTIDE,010,4\n002,PEPTIDE,010,16\n",
        encoding="utf-8",
    )
    values = profiles.peptide_matrix(path, {"010": "A"})
    assert values.index.get_level_values("ProteinName").tolist() == ["001", "002"]
    assert values["010"].tolist() == [2.0, 4.0]
