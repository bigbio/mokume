# Architecture

mokume ships as one installable distribution, the `mokume` wheel. It contains
the compiled `mokume._mokume` extension, a thin Python API, a `mokume` console
command, and the Python periphery. It does not ship a separate Rust executable.

For Rust-backed commands, computed values are single-sourced in the kernel.
Plotting, interactive reports, and piBAQ QC read the tables the kernel writes;
TissueMap derives a downstream atlas from QPX outputs. Explicit Python-only
method fallbacks compute capabilities that the kernel does not provide. These
periphery and fallback paths are documented separately below.

## The Rust wheel

```mermaid
flowchart TB
    subgraph rust["Rust compute kernel (crates/)"]
        crates["mokume-pipeline / mokume-core<br/>quantification · normalization · imputation<br/>differential expression · ComBat batch correction"]
        command_crate["crates/mokume-command<br/>clap parsing + dispatch library"]
        py_crate["crates/mokume-py (PyO3)"]
        crates --> command_crate
        command_crate --> py_crate
    end

    ext["mokume._mokume extension<br/>(maturin build, in-process)"]
    py_crate --> ext

    subgraph wheel["pip install mokume (the wheel)"]
        ext
        api["thin Python API<br/>features2proteins() · peptides2protein() · run([...])"]
        console["mokume console command<br/>unified Python entry point"]
        periphery["Python periphery<br/>rust/python/mokume/commands/*"]
        ext --> api
        ext --> console
        console --> periphery
    end

    out["kernel output<br/>protein matrix CSV · peptide parquet · piBAQ TSV · DE CSV"]
    qpx["QPX data"]
    api --> out
    console --> out
    out -. plots and reports .-> periphery
    qpx -. TissueMap .-> periphery
    periphery --> figs["plots · tissue maps · HTML reports"]
```

The wheel entry point routes the three commands under `mokume quantify` and
`correct-batches` through the same `clap`
definition as the Python compute wrappers, so their flag handling stays
single-sourced in Rust. It routes the optional plotting, reporting, and
TissueMap commands to their Python periphery modules.

## In-process, no subprocess

The `mokume` console command and `import mokume;
mokume.features2proteins(...)` both call the compiled `mokume._mokume`
extension, which executes the Rust pipeline in the current process. This is the
PyO3/maturin layout used by projects such as polars and pydantic-core: Python
imports a compiled Rust extension rather than driving an external program.

!!! note "Why this matters"
    There is exactly one Rust implementation of every quantity. The installed
    `mokume` command, `mokume.features2proteins(...)`, and `mokume.run([...])`
    all reach the same Rust code.

## Rust-native compute and the Python periphery

The periphery lives in `rust/python/mokume/commands/` and is reached **only**
through the wheel. Its public workflows are available from both the unified CLI
and Python API:

- `mokume plot tsne`, `mokume plot pca`, `mokume plot de`, `mokume interactive-report` —
  plots and the HTML report built from the `features2proteins` matrix / DE CSVs.
- `mokume tissuemap` — downstream per-dataset normalization, batch correction,
  tissue-specificity scoring, embeddings, and atlas plots from QPX outputs.
- `mokume.peptides2protein_qc` — the piBAQ `--qc-report` PDF renderer.

Plotting and reporting render kernel tables without re-running the
kernel-supported computation. TissueMap performs its documented downstream
analysis, while the `missforest` imputer is an explicit fallback for an operation
the kernel does not provide (see
[Rust Wheel](rust-wheel.md), [Python Periphery](periphery/index.md), and
[Analysis Fallbacks](periphery/analysis-fallbacks.md)).

piBAQ is a deliberate cross-language path within the base wheel: Python reads the
installed pyOpenMS `ProteaseDB` and digests the FASTA, PyO3 transfers the complete
protein-to-theoretical-peptide map, and Rust performs family discovery,
shared-peptide allocation, denominators, TPA, normalization, and output. Each
run at the default `debug` level (or explicit `info`) logs the pyOpenMS version,
canonical enzyme, catalog SHA-256, length bounds, and missed-cleavage count so
the runtime digest is traceable.

## The Mokume Plugin

Agentic recommendation is shipped as an installable host plugin under
`plugins/mokume/`. The bundle contains one skill, automatic local MCP
configuration, and a committed knowledge snapshot. Its MCP process is provided
by `mokume[plugin]` in the default Rust-backed wheel. This path uses the model
and credentials already owned by Codex or Claude Code.

The host model reads the skill and calls `mokume.inspect_dataset` with a
two-condition contrast to receive a contrast-scoped typed profile, deterministic
diagnostics, compatible evidence, and a bounded generation contract. It returns
an exact recommendation block to
`mokume.evaluate_recommendation`, which validates the block before running the
Rust matrix APIs. A third tool, `mokume.search_knowledge`, returns
explanation-only benchmark evidence and dataset summaries. Mokume never receives
the Plugin host's model API key.

The scientific boundary is explicit: ground-truth datasets may be ranked with
Score A; unlabelled datasets remain exploratory and have no winner. The plugin
starts from a protein matrix, so upstream quantification is provenance rather
than an executable search axis.
