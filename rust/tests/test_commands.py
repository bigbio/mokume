"""The relocated periphery command modules import and expose ``main(argv)``."""

import functools
import importlib
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

COMMAND_MODULES = [
    "visualize",
    "tissuemap",
    "de_plots",
    "profile",
    "interactive_report",
    "peptides2protein_qc",
    "peptides2protein_pibaq",
]

PUBLIC_CLI_PATHS = (
    ("tissuemap",),
    ("interactive-report",),
    ("plot", "pca"),
    ("plot", "tsne"),
    ("plot", "de"),
    ("plot", "profile"),
)


@pytest.mark.parametrize("name", COMMAND_MODULES)
def test_command_module_imports_with_main(name):
    """Each relocated periphery command must expose a callable entrypoint."""
    module = importlib.import_module(f"mokume.commands.{name}")
    assert callable(getattr(module, "main", None))


def test_console_root_help_covers_the_installed_wheel(monkeypatch, capsys):
    """The PyPI entry point must advertise native and periphery workflows."""
    entrypoint = importlib.import_module("mokume.__main__")
    monkeypatch.setattr(entrypoint.sys, "argv", ["mokume", "--help"])

    with pytest.raises(SystemExit) as exc_info:
        entrypoint.main()

    assert exc_info.value.code == 0
    output = capsys.readouterr().out
    assert "quantify" in output
    assert "plot" in output
    assert "interactive-report" in output
    assert output.count("[requires: mokume[analysis]]") == 2
    assert "mokume[plotting]" not in output
    assert "mokume[reports]" not in output
    assert "--log-level <LEVEL>" in output
    assert "--log-file <FILE>" in output
    assert "mcp serve" not in output


def test_console_without_a_command_prints_unified_help(monkeypatch, capsys):
    """A missing command must not fall back to Rust-only discovery output."""
    entrypoint = importlib.import_module("mokume.__main__")
    monkeypatch.setattr(entrypoint.sys, "argv", ["mokume"])

    with pytest.raises(SystemExit) as exc_info:
        entrypoint.main()

    assert exc_info.value.code == 2
    assert "quantify" in capsys.readouterr().err


@pytest.mark.parametrize("path", PUBLIC_CLI_PATHS)
def test_console_periphery_help_uses_public_command_path(path, monkeypatch, capsys):
    """Each advertised workflow must have direct command-specific help."""
    entrypoint = importlib.import_module("mokume.__main__")
    monkeypatch.setattr(entrypoint.sys, "argv", ["mokume", *path, "--help"])

    with pytest.raises(SystemExit) as exc_info:
        entrypoint.main()

    assert exc_info.value.code == 0
    assert f"usage: mokume {' '.join(path)}" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("path", "expected_value_names"),
    [
        (("tissuemap",), ("--input <DIR>", "--threads <N>")),
        (("plot", "pca"), ("--protein-matrix <FILE>", "--output <FILE>")),
        (("plot", "tsne"), ("--input <DIR>", "--pattern <GLOB>")),
        (
            ("plot", "de"),
            ("--outdir <DIR>", "<GROUP_A> <GROUP_B> <DE_FILE>"),
        ),
        (
            ("interactive-report",),
            ("--output <FILE>", "<GROUP_A> <GROUP_B> <DE_FILE>"),
        ),
    ],
)
def test_console_periphery_help_uses_semantic_value_names(
    path, expected_value_names, monkeypatch, capsys
):
    """Periphery help should match the concise metavar style of the Rust CLI."""
    entrypoint = importlib.import_module("mokume.__main__")
    monkeypatch.setattr(entrypoint.sys, "argv", ["mokume", *path, "--help"])

    with pytest.raises(SystemExit) as exc_info:
        entrypoint.main()

    assert exc_info.value.code == 0
    output = capsys.readouterr().out
    for expected in expected_value_names:
        assert expected in output


def test_tissuemap_help_uses_possible_values_label(monkeypatch, capsys):
    """Fixed Python choices should use the same label as the Rust CLI."""
    entrypoint = importlib.import_module("mokume.__main__")
    monkeypatch.setattr(entrypoint.sys, "argv", ["mokume", "tissuemap", "--help"])

    with pytest.raises(SystemExit) as exc_info:
        entrypoint.main()

    assert exc_info.value.code == 0
    output = capsys.readouterr().out
    assert "[possible values: mindet, minprob" in output
    assert "[possible values: tsne, umap]" in output
    assert "choices:" not in output


@pytest.mark.parametrize(
    ("embedding", "message"),
    [
        ({"imputation_method": "impsec"}, "imputation_method must be one of"),
        (
            {"imputation_n_neighbors": 0},
            "imputation_n_neighbors must be greater than zero",
        ),
    ],
)
def test_tissuemap_rejects_an_invalid_imputation_config(embedding, message, tmp_path):
    """A config-file typo is reported before any dataset is imputed."""
    config_module = pytest.importorskip("mokume.tissuemap.config")
    command = importlib.import_module("mokume.commands.tissuemap")
    config = config_module.TissueMapConfig(
        input=config_module.InputConfig(scan_dir=tmp_path),
        embedding=config_module.EmbeddingConfig(**embedding),
    )

    assert message in command._config_error(config)


def test_console_dispatches_periphery_arguments(monkeypatch):
    """Periphery argv must reach its module without being parsed by Rust."""
    observed = {}
    module = SimpleNamespace(
        main=lambda args: observed.update(args=args) or 0,
    )
    entrypoint = importlib.import_module("mokume.__main__")
    monkeypatch.setattr(
        entrypoint.importlib,
        "import_module",
        lambda name: (
            module
            if name == "mokume.commands.tissuemap"
            else pytest.fail(f"unexpected import: {name}")
        ),
    )
    monkeypatch.setattr(
        entrypoint.sys,
        "argv",
        [
            "mokume",
            "--log-level",
            "warn",
            "tissuemap",
            "--input",
            "datasets",
        ],
    )

    with pytest.raises(SystemExit) as exc_info:
        entrypoint.main()

    assert exc_info.value.code == 0
    assert observed["args"] == ["--input", "datasets"]


def test_console_dispatches_mcp_without_knowledge_path(monkeypatch):
    """Global logging options must be consumed before MCP argparse runs."""
    observed = {}
    module = SimpleNamespace(
        main=lambda args: observed.update(args=args) or 0,
    )

    def import_module(name):
        if name == "mokume.agentic.mcp_server":
            return module
        raise AssertionError(f"unexpected import: {name}")

    def configure_logging(**kwargs):
        observed["logging"] = kwargs

    entrypoint = importlib.import_module("mokume.__main__")
    monkeypatch.setattr(
        entrypoint.importlib,
        "import_module",
        import_module,
    )
    monkeypatch.setattr(
        entrypoint,
        "configure_logging",
        configure_logging,
    )
    monkeypatch.setattr(
        entrypoint.sys,
        "argv",
        [
            "mokume",
            "--log-level",
            "info",
            "mcp",
            "serve",
            "--log-file",
            "mokume.log",
        ],
    )

    with pytest.raises(SystemExit) as exc_info:
        entrypoint.main()

    assert exc_info.value.code == 0
    assert observed["args"] == []
    assert observed["logging"] == {"level": "info", "log_file": "mokume.log"}


def test_console_global_version_does_not_enter_mcp(monkeypatch, capsys):
    """The global version flag must not require MCP-specific arguments."""
    entrypoint = importlib.import_module("mokume.__main__")
    package = SimpleNamespace(__version__="0.2.0")
    monkeypatch.setattr(entrypoint.importlib, "import_module", lambda _name: package)
    monkeypatch.setattr(
        entrypoint.sys,
        "argv",
        ["mokume", "mcp", "serve", "--version"],
    )

    with pytest.raises(SystemExit) as exc_info:
        entrypoint.main()

    assert exc_info.value.code == 0
    assert capsys.readouterr().out == "0.2.0\n"


def test_pibaq_qc_wrapper_accepts_global_options_before_subcommand(monkeypatch):
    """Global options must not prevent post-command piBAQ QC rendering."""
    observed = {}
    package = SimpleNamespace(
        _run_cli=lambda _args: 0,
        peptides2protein_qc=lambda **kwargs: observed.update(kwargs),
    )
    entrypoint = importlib.import_module("mokume.__main__")
    argv = [
        "mokume",
        "--log-level",
        "warn",
        "quantify",
        "peptides2protein",
        "--quant-method",
        "pibaq",
        "--normalize",
        "--qc-report",
        "qc.pdf",
        "-o",
        "proteins.tsv",
    ]
    monkeypatch.setattr(entrypoint.sys, "argv", argv)
    monkeypatch.setattr(entrypoint.importlib, "import_module", lambda _name: package)

    with pytest.raises(SystemExit) as exc_info:
        entrypoint.main()

    assert exc_info.value.code == 0
    assert observed == {
        "protein_table": "proteins.tsv",
        "qc_report": "qc.pdf",
        "plot_column": "PiBAQPpb",
        "tpa": False,
        "ruler": False,
    }


def test_pibaq_qc_wrapper_accepts_equals_syntax_without_verbose():
    """An explicit QC path requests rendering without a separate verbose flag."""
    observed = {}
    package = SimpleNamespace(
        peptides2protein_qc=lambda **kwargs: observed.update(kwargs)
    )
    entrypoint = importlib.import_module("mokume.__main__")

    render_qc = getattr(entrypoint, "_render_requested_pibaq_qc")
    render_qc(
        [
            "quantify",
            "peptides2protein",
            "--quant-method=pibaq",
            "--qc-report=qc.pdf",
            "--output=proteins.tsv",
        ],
        package,
    )

    assert observed["qc_report"] == "qc.pdf"


def test_python_compute_wrapper_runs_requested_pibaq_qc(monkeypatch):
    """The in-process Python wrapper must not accept qc_report as a no-op."""
    observed = {}
    package = importlib.import_module("mokume")
    monkeypatch.setattr(package, "_prepare_pibaq_digest", lambda _args: None)
    monkeypatch.setattr(package, "_native_run", lambda _args: None)
    monkeypatch.setattr(
        package,
        "peptides2protein_qc",
        lambda **kwargs: observed.update(kwargs),
    )

    package.peptides2protein(
        quant_method="pibaq",
        peptides="peptides.tsv",
        fasta="proteins.fasta",
        output="proteins.tsv",
        qc_report="qc.pdf",
    )

    assert observed["protein_table"] == "proteins.tsv"
    assert observed["qc_report"] == "qc.pdf"


def test_non_pibaq_qc_report_does_not_render_pibaq_qc():
    """A QC path for another method must not invoke the piBAQ renderer."""
    package = SimpleNamespace(
        peptides2protein_qc=lambda **_kwargs: pytest.fail("unexpected piBAQ QC")
    )
    entrypoint = importlib.import_module("mokume.__main__")

    render_qc = getattr(entrypoint, "_render_requested_pibaq_qc")
    render_qc(
        [
            "quantify",
            "peptides2protein",
            "--quant-method",
            "top3",
            "--qc-report",
            "qc.pdf",
            "--output",
            "proteins.tsv",
        ],
        package,
    )


def test_pibaq_compat_command_qc_report_enables_rendering(monkeypatch):
    """The compatibility command treats an explicit QC path as a render request."""
    captured = {}
    module = importlib.import_module("mokume.commands.peptides2protein_pibaq")
    pibaq_module = SimpleNamespace(
        peptides_to_protein=lambda **kwargs: captured.update(kwargs)
    )
    monkeypatch.setattr(
        module.importlib,
        "import_module",
        lambda _name: pibaq_module,
    )

    result = module.main(
        [
            "--peptides",
            "peptides.tsv",
            "--fasta",
            "proteins.fasta",
            "--enzyme",
            "Trypsin",
            "--output",
            "proteins.tsv",
            "--qc-report",
            "qc.pdf",
        ]
    )

    assert result == 0
    assert captured["verbose"] is True
    assert captured["qc_report"] == "qc.pdf"


def test_tissuemap_config_values_are_not_overridden_by_parser_defaults(
    tmp_path, monkeypatch
):
    """Omitted CLI options must preserve values loaded from TissueMap YAML."""
    scan_dir = tmp_path / "datasets"
    scan_dir.mkdir()
    output_dir = tmp_path / "configured-output"
    config_path = tmp_path / "tissuemap.yaml"
    config_path.write_text(
        "\n".join(
            (
                "n_jobs: 3",
                "input:",
                f"  scan_dir: {scan_dir}",
                "output:",
                f"  output_dir: {output_dir}",
            )
        ),
        encoding="utf-8",
    )
    captured = {}

    def capture_pipeline(config):
        """Return a no-op pipeline while retaining its resolved configuration."""
        captured["config"] = config
        return SimpleNamespace(run=lambda: True)

    monkeypatch.setitem(
        sys.modules,
        "mokume.tissuemap.pipeline",
        SimpleNamespace(TissueMapPipeline=capture_pipeline),
    )
    module = importlib.import_module("mokume.commands.tissuemap")

    assert module.main(["--config", str(config_path)]) == 0

    config = captured["config"]
    assert config.n_jobs == 3
    assert config.input.scan_dir == scan_dir
    assert config.output.output_dir == output_dir


@pytest.mark.parametrize(("succeeded", "status"), [(True, 0), (False, 1)])
def test_tissuemap_exit_status_follows_the_pipeline(
    tmp_path, monkeypatch, succeeded, status
):
    """A missing or failed dataset makes ``mokume tissuemap`` exit non-zero."""
    monkeypatch.setitem(
        sys.modules,
        "mokume.tissuemap.pipeline",
        SimpleNamespace(
            TissueMapPipeline=lambda config: SimpleNamespace(run=lambda: succeeded)
        ),
    )
    entrypoint = importlib.import_module("mokume.__main__")
    monkeypatch.setattr(
        entrypoint.sys, "argv", ["mokume", "tissuemap", "--input", str(tmp_path)]
    )

    with pytest.raises(SystemExit) as exc_info:
        entrypoint.main()

    assert exc_info.value.code == status


def test_tissuemap_wrapper_is_callable_after_the_package_import(tmp_path):
    """``mokume.tissuemap(...)`` keeps working once ``mokume.tissuemap`` is imported."""
    mokume = importlib.import_module("mokume")
    importlib.import_module("mokume.tissuemap.config")

    mokume.tissuemap(generate_config=str(tmp_path / "first.yaml"))
    mokume.tissuemap(generate_config=str(tmp_path / "second.yaml"))

    assert (tmp_path / "second.yaml").is_file()


@pytest.mark.parametrize(
    "content,match",
    [
        ("unknown: true\n", "Unknown TissueMap config keys"),
        ("input:\n  unknown: true\n", "Unknown keys in 'input' section"),
    ],
)
def test_tissuemap_config_rejects_unknown_keys(tmp_path, content, match):
    """Unknown top-level and section keys must fail closed."""
    config_path = tmp_path / "tissuemap.yaml"
    config_path.write_text(content, encoding="utf-8")
    config_module = importlib.import_module("mokume.tissuemap.config")

    with pytest.raises(ValueError, match=match):
        config_module.load_config(config_path)


def test_visualize_reads_tab_delimited_protein_tables(tmp_path, monkeypatch):
    """Visualization must honor the delimiter of protein table inputs."""
    protein_path = tmp_path / "demo-proteins.tsv"
    protein_path.write_text(
        "ProteinName\tSampleID\tPiBAQLog\n"
        "P1\tS1\t1.0\n"
        "P2\tS1\t2.0\n"
        "P1\tS2\t1.1\n"
        "P2\tS2\t2.1\n"
        "P1\tS3\t1.2\n"
        "P2\tS3\t2.2\n",
        encoding="utf-8",
    )
    module = importlib.import_module("mokume.commands.visualize")
    plotting = importlib.import_module("mokume.plotting")

    monkeypatch.setattr(
        plotting,
        "compute_pca_with_plot",
        lambda frame, n_components: frame.iloc[:, :1],
    )
    monkeypatch.setattr(plotting, "plot_tsne", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        module,
        "_compute_tsne_compat",
        lambda frame: pd.DataFrame(
            {"tSNE1": [0.0] * len(frame), "tSNE2": [0.0] * len(frame)},
            index=frame.index,
        ),
    )

    assert (
        module.main(["--input", str(tmp_path), "--output", str(tmp_path / "tsne.pdf")])
        == 0
    )


def test_visualize_requires_output(tmp_path):
    """The public t-SNE command must not write to an implicit legacy filename."""
    module = importlib.import_module("mokume.commands.visualize")

    with pytest.raises(SystemExit) as exc_info:
        module.main(["--input", str(tmp_path)])

    assert exc_info.value.code == 2


@pytest.mark.parametrize(
    "module_name,args,mode,match",
    [
        (
            "de_plots",
            ["--protein-matrix", "proteins.csv", "--outdir", "plots"],
            "de",
            "select --volcano, --heatmap or --ma",
        ),
        (
            "de_plots",
            [
                "--protein-matrix",
                "proteins.csv",
                "--outdir",
                "plots",
                "--volcano",
                "--contrast",
                "B-A",
                "B",
                "A",
                "de.csv",
                "--protein-groups",
                "groups.tsv",
            ],
            "de",
            "--protein-groups/--expected-log2fc require --ma",
        ),
        (
            "de_plots",
            [
                "--protein-matrix",
                "proteins.csv",
                "--output",
                "pca.png",
            ],
            "pca",
            "required: -s/--sdrf",
        ),
        (
            "interactive_report",
            [
                "--protein-matrix",
                "proteins.csv",
                "--sdrf",
                "data.sdrf.tsv",
                "--output",
                "report.html",
                "--plot-dir",
                "plots",
            ],
            None,
            "unrecognized arguments: --plot-dir plots",
        ),
        (
            "peptides2protein_pibaq",
            [
                "--peptides",
                "peptides.tsv",
                "--fasta",
                "proteins.fasta",
                "--enzyme",
                "Trypsin",
                "--output",
                "proteins.tsv",
                "--ploidy",
                "2",
            ],
            None,
            "--ploidy/--organism/--cpc require --ruler",
        ),
    ],
)
def test_periphery_commands_reject_options_that_would_be_ignored(
    module_name, args, mode, match, capsys
):
    """Periphery commands must reject options outside their active path."""
    module = importlib.import_module(f"mokume.commands.{module_name}")

    with pytest.raises(SystemExit) as exc_info:
        if mode is None:
            module.main(args)
        else:
            module.main(args, mode=mode)
    if isinstance(exc_info.value.code, str):
        assert match in exc_info.value.code
    else:
        assert exc_info.value.code == 2
        assert match in capsys.readouterr().err


def test_tissuemap_generate_config_rejects_run_options(tmp_path):
    """Config generation must reject execution-only overrides."""
    module = importlib.import_module("mokume.commands.tissuemap")

    code = module.main(
        [
            "--generate-config",
            str(tmp_path / "config.yaml"),
            "--threads",
            "24",
        ]
    )

    assert code == 2
    assert not (tmp_path / "config.yaml").exists()


@pytest.mark.parametrize(
    ("n_samples", "n_proteins", "error"),
    [
        (3, 2, None),
        (2, 2, "at least 3 samples"),
        (3, 1, "at least 2 effective features"),
    ],
)
def test_tsne_handles_small_protein_tables(tmp_path, n_samples, n_proteins, error):
    rows = ["ProteinName\tSampleID\tPiBAQLog"]
    for sample in range(n_samples):
        for protein in range(n_proteins):
            rows.append(
                f"{protein:03d}\t{sample:03d}\t{sample ** (protein + 1) + protein}"
            )
    (tmp_path / "demo-proteins.tsv").write_text("\n".join(rows), encoding="utf-8")
    module = importlib.import_module("mokume.commands.visualize")
    output = tmp_path / "tsne.pdf"
    argv = ["--input", str(tmp_path), "--output", str(output)]
    if error:
        with pytest.raises(SystemExit, match=error):
            module.main(argv)
    else:
        assert module.main(argv) == 0
        assert output.stat().st_size > 0


def test_tsne_uses_fixed_seed(monkeypatch):
    manifold = importlib.import_module("sklearn.manifold")
    options = []
    tsne = manifold.TSNE

    @functools.wraps(tsne)
    def capture(**kwargs):
        options.append(kwargs)
        return tsne(**kwargs)

    monkeypatch.setattr(manifold, "TSNE", capture)
    visualize = importlib.import_module("mokume.commands.visualize")
    frame = pd.DataFrame({"PC1": [0.0, 1.0, 3.0, 4.0], "PC2": [1.0, 0.0, 3.0, 2.0]})
    compute_tsne = getattr(visualize, "_compute_tsne_compat")
    first = compute_tsne(frame, perplexity=1.0)
    second = compute_tsne(frame, perplexity=1.0)
    assert [entry.get("random_state") for entry in options] == [0, 0]
    pd.testing.assert_frame_equal(first, second)


@pytest.mark.parametrize("delimiter", [",", "\t"])
def test_tsne_keeps_text_protein_and_sample_ids(tmp_path, monkeypatch, delimiter):
    rows = [
        ("ProteinName", "SampleID", "PiBAQLog"),
        ("001", "01", "3"),
        ("NA", "01", "4"),
        ("001", "02", "NA"),
        ("NA", "02", "6"),
        ("001", "NA", "5"),
        ("NA", "NA", "7"),
    ]
    (tmp_path / "demo-proteins.tsv").write_text(
        "\n".join(delimiter.join(row) for row in rows), encoding="utf-8"
    )
    plotting = importlib.import_module("mokume.plotting")

    def check_pca(matrix, n_components):
        assert matrix.columns.tolist() == ["001", "NA"]
        assert matrix.index.get_level_values("SampleID").tolist() == ["01", "02", "NA"]
        assert matrix.loc[("02", "demo"), "001"] == 0
        assert n_components == 2
        return matrix

    monkeypatch.setattr(plotting, "compute_pca_with_plot", check_pca)
    module = importlib.import_module("mokume.commands.visualize")
    output = tmp_path / "tsne.pdf"
    assert module.main(["--input", str(tmp_path), "--output", str(output)]) == 0
