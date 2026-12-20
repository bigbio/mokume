# Installation

## From PyPI

```bash
pip install mokume
```

!!! warning "PyPI still serves 0.1.0"

    Until 0.2.0 is published, `pip install mokume` installs 0.1.0, the earlier
    pure-Python release, whose `maxlfq` is a DirectLFQ-style trace alignment
    rather than the MaxLFQ solver. Install 0.2.0 [from source](#from-source).

`pip install mokume` installs the compiled Rust compute kernel
(`mokume._mokume`), its Python API and periphery, the `mokume` console command,
and pyOpenMS. The base pyOpenMS dependency supplies the runtime protease catalog
and FASTA digestion for both piBAQ commands and brings numpy and matplotlib.
Mokume declares pandas directly. Extras select the additional Python stacks
needed by each periphery command.

!!! note "Console command"

    The package installs one `mokume` console command. Its root help lists the
    `quantify` command group, standalone batch correction, and the optional
    Python periphery workflows.

### Optional Extras

mokume uses optional dependencies for the periphery commands:

=== "Analysis"

    ```bash
    pip install mokume[analysis]
    ```

    Enables `mokume plot tsne`, `mokume plot pca`, `mokume plot de`, the piBAQ
    QC report, `mokume interactive-report`, and the QC / workflow-comparison
    reports (numpy, pandas, scipy, scikit-learn, matplotlib, seaborn, plotly).

=== "TissueMap"

    ```bash
    pip install mokume[tissuemap]
    ```

    Enables `mokume tissuemap` for per-dataset tissue atlas analysis, including
    AdaTiSS tissue-specificity scoring, embeddings, and atlas plots (scanpy,
    anndata, umap-learn, matplotlib, seaborn, pyarrow).

=== "Mokume Plugin"

    ```bash
    pip install "mokume[plugin]"
    ```

    This optional MCP workflow requires Python 3.10 or newer.

    Installs the local MCP service used by the installable Mokume Plugin. The
    plugin host owns the model and credentials; Mokume does not need a model API
    key. Continue with the [plugin installation](user-guide/agentic-plugin.md).

=== "Everything"

    ```bash
    pip install mokume[all]
    ```

    Installs all optional periphery and local MCP dependencies.

## From Source

The wheel is built with maturin, which compiles the internal `crates/mokume-py`
PyO3 binding crate into the `mokume._mokume` extension and packages it with the
Python periphery. The maturin project lives in `rust/`:

```bash
git clone https://github.com/bigbio/mokume
cd mokume
pip install ./rust            # builds the extension via the maturin backend
```

The build needs the Rust toolchain that `rust/rust-toolchain.toml` pins
(1.100.0; rustup installs it on first use) and CMake, which builds the bundled
HDF5 library.

For a development checkout, build the extension in place with `maturin develop`
run from `rust/`; the periphery is plain Python and needs no separate build
step.

## Using Conda

```bash
mamba env create -f rust/environment.yaml
conda activate mokume
pip install ./rust
```

## Requirements

- Python >= 3.10, also for the optional Plugin/MCP workflow
- If `pip install mokume` installs 0.1.0, the earlier pure-Python release,
  either Python is older than 3.10 or pyOpenMS 3.3 or newer has no wheel for
  the platform (for example macOS before 13 on Intel or before 14 on Apple
  silicon), and pip fell back to 0.1.0 without an error
- pyOpenMS is a base dependency. piBAQ reads every protease registered by the
  installed runtime, digests the FASTA in Python, and passes the complete
  theoretical-peptide map into the Rust kernel. pyOpenMS brings numpy and
  matplotlib. Mokume declares pandas directly
- Periphery extras select additional packages such as scipy, scikit-learn,
  pyarrow, plotly, scanpy, and friends for the commands that need them
- The quantification methods (DirectLFQ, MaxLFQ, piBAQ, TopN, Sum, Median,
  Ratio, `vref-median`, ABD, count methods), ComBat batch correction, DE methods
  (limma, DEqMS, proDA, LimROTS, ROTS), and all 14 imputation methods run in the
  **native Rust kernel** — no R or rpy2 required. ComBat is checked against
  Bioconductor sva 3.58.0
- The Mokume Plugin requires an agent host plus `mokume[plugin]`; its bundled
  stdio MCP server is started by the host and calls mokume's Rust-backed matrix
  APIs
