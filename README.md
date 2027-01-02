# mokume

[![Rust](https://github.com/bigbio/mokume/actions/workflows/rust.yml/badge.svg)](https://github.com/bigbio/mokume/actions/workflows/rust.yml)
[![Wheels](https://github.com/bigbio/mokume/actions/workflows/wheels.yml/badge.svg)](https://github.com/bigbio/mokume/actions/workflows/wheels.yml)
[![PyPI version](https://badge.fury.io/py/mokume.svg)](https://badge.fury.io/py/mokume)
![PyPI - Downloads](https://img.shields.io/pypi/dm/mokume)

**mokume** is a comprehensive proteomics quantification toolkit: it turns
peptide-level mass-spectrometry intensities into protein expression matrices,
with built-in normalization, imputation, batch correction, and differential
expression. It supports piBAQ, TopN, MaxLFQ, and DirectLFQ for label-free data,
ratio and virtual-reference median (`vref-median`) quantification for TMT and
SILAC, is designed for the [quantms](https://github.com/bigbio/quantms)
ecosystem, and works as both a Python library and a command-line tool.

mokume is an evolution of [ibaqpy](https://github.com/bigbio/ibaqpy), extended
well beyond the original iBAQ workflow to a broader range of quantification,
normalization, and differential-expression methods.

## Why "mokume"?

*[Mokume-gane](https://en.wikipedia.org/wiki/Mokume-gane)* (木目金, "wood-grain
metal") is a Japanese metalworking technique that fuses layers of different
metals into a single piece with a distinctive flowing pattern. mokume does the
same with proteomics data: it melds many noisy, overlapping peptide intensities
into one coherent protein expression profile.

## Repository layout

```text
mokume/
├── .agents/         # Codex marketplace metadata
├── .claude-plugin/  # Claude Code marketplace metadata
├── docs/            # documentation site (mkdocs)
├── plugins/         # Codex/Claude plugin (shared skill + MCP + knowledge)
└── rust/            # the `mokume` wheel
```

- **`rust/crates/`** — the Rust compute kernel: quantification, normalization,
  imputation, batch correction, and differential expression, exposed in-process
  through the compiled `mokume._mokume` extension and the `mokume` console
  command.
- **`rust/python/mokume/`** — the Python layer: keyword wrappers around the
  kernel, plus the plotting, reporting, TissueMap, and agentic periphery that
  reads the tables the kernel writes.

## Installation

Install `mokume` from PyPI:

```bash
pip install mokume
```

The base wheel contains the native quantification, normalization, imputation,
batch-correction, and differential-expression kernel. It also installs pyOpenMS,
which brings numpy and matplotlib. Mokume declares pandas directly. piBAQ reads
the pyOpenMS runtime's complete protease catalog and passes the theoretical
peptide map into the Rust kernel. Extras select Mokume's additional periphery
stacks:

```bash
pip install "mokume[analysis]"   # plots, reports, QC, and workflow comparison
pip install "mokume[tissuemap]"  # tissue-specificity pipeline
pip install "mokume[plugin]"     # local MCP service used by the Mokume Plugin
pip install "mokume[all]"        # all Python periphery dependencies
```

The installed `mokume --help` lists both the Rust-native compute commands and
the optional Python periphery workflows. After installing the matching extra,
run `mokume plot tsne`, `mokume plot pca`, `mokume plot de`,
`mokume interactive-report`, or `mokume tissuemap` directly.

Mokume and the optional Plugin/MCP workflow require Python 3.10 or newer.
If `pip install mokume` installs 0.1.0, the earlier pure-Python release,
either Python is older than 3.10 or pyOpenMS 3.3 or newer has no wheel for the
platform (for example macOS before 13 on Intel or before 14 on Apple silicon),
and pip fell back to 0.1.0 without an error.

See [Installation](docs/installation.md).

## Quick start

Run the full pipeline from a quantms feature table to a protein matrix:

```bash
mokume quantify features2proteins \
  --parquet features.parquet \
  --sdrf samples.sdrf.tsv \
  --quant-method maxlfq \
  --output proteins.csv
```

Add differential expression by passing one or more contrasts; a DE option
enables the stage directly:

```bash
mokume quantify features2proteins \
  --parquet features.parquet \
  --sdrf samples.sdrf.tsv \
  --quant-method maxlfq \
  --de-contrast "Treatment" "Control" \
  --output proteins.csv --de-output de_results.csv
```

The same kernel runs in-process from Python:
`mokume.features2proteins(parquet="features.parquet", sdrf="samples.sdrf.tsv", quant_method="maxlfq", output="proteins.csv")`.
Each keyword argument maps to a CLI flag; see
[CLI & Python interfaces](docs/rust-wheel.md).

## Running different analyses

One `features2proteins` command drives every workflow — swap a flag to change
the analysis. Each snippet is a complete run; deeper options are one link away.

**Relative quantification** — pick a method with `--quant-method` (`maxlfq`,
`directlfq`, `top3` / `top5` / any `top<N>`, `sum`, ...):

```bash
mokume quantify features2proteins \
  --parquet features.parquet --sdrf samples.sdrf.tsv \
  --quant-method maxlfq \
  --output proteins.csv
```

**Absolute expression (piBAQ)** — add a FASTA to get piBAQ / TPA /
ProteomicRuler abundances instead of relative intensities:

```bash
mokume quantify features2proteins \
  --parquet features.parquet --sdrf samples.sdrf.tsv \
  --quant-method pibaq --fasta proteome.fasta \
  --output proteins_pibaq.csv
```

**Differential expression** — append one or more contrasts to any of
the above (see [Differential expression](#differential-expression) for methods
and FDR control):

```bash
mokume quantify features2proteins \
  --parquet features.parquet --sdrf samples.sdrf.tsv \
  --quant-method maxlfq \
  --de-contrast "Treatment" "Control" \
  --output proteins.csv --de-output de_results.csv
```

Runnable examples per analysis: [quantification methods](docs/examples/quantification.md)
· [absolute expression / piBAQ](docs/examples/absolute-expression.md)
· [differential expression](docs/examples/differential-expression.md)
· [CPTAC UCEC total proteome](docs/examples/cptac-ucec.md)
· [PXD030304 cell-line atlas](docs/examples/pxd030304-cell-lines.md).

## Commands

| Command | What it does |
| --- | --- |
| `quantify features2proteins` | Full pipeline: feature table → protein quantification matrix |
| `quantify features2peptides` | Aggregate features to peptide-level intensities |
| `quantify peptides2protein` | Roll peptide intensities up to protein quantities |
| `quantify features2sites` | TMT site-level log2 ratios of localized modifications (phospho, acetyl, GG) |
| `correct-batches` | Standalone ComBat batch correction (with AnnData export) |
| `plot tsne` / `plot pca` / `plot de` | Static t-SNE, PCA, volcano, and heatmap plots (`analysis` extra) |
| `plot profile` | One peptide and protein profile PNG per requested protein (`analysis` extra) |
| `interactive-report` | Interactive HTML DE report (`analysis` extra) |
| `tissuemap` | Per-dataset tissue proteome atlas pipeline (`tissuemap` extra) |

## Quantification and methods

`features2proteins` runs these stages in order:

<p align="center">
  <img src="docs/assets/pipeline.svg" alt="The mokume quantify features2proteins pipeline: source data through quantify, normalize, impute, batch-correct, and differential expression, with the best-known methods at each stage" width="100%">
</p>

- **Quantification:** `maxlfq`, `directlfq`, `pibaq`, `top<N>` (`top3`, `top5`,
  `top10`, ... — the N is part of the method name), `sum`, `median`, `ratio`
  (TMT and SILAC, with `--ratio-normalization median`), `vref-median` (TMT
  virtual-reference median), `abd`, `intensity`, `peptide-count`, and
  `spectral-count`. `peptide-count` counts distinct canonical peptides from
  feature QPX; true `spectral-count` pairs PSM QPX (`--psm`) with its feature
  QPX (`--parquet`) and counts each unique QPX `psm_id`. piBAQ requires a
  FASTA; TopN, MaxLFQ, and Sum do not. The two count methods reject intensity
  normalization, `--protein-median-center`, and IRS rather than silently
  accepting no-op scaling.
- **Normalization:** run-level, sample-level (`hierarchical`, `global-median`,
  `condition-median`, `quantile`, `rlr`, `loess`, `tmm`, `median-center`,
  `mean-center`), IRS for multi-plex TMT, and `--protein-median-center`.
- **Imputation:** 14 native Rust imputers, from simple (`mean`, `median`,
  `most_frequent`, `zero`) and left-censored (`mindet`, `minprob`, `qrilc`) to
  local-similarity (`knn`, `seqknn`) and matrix-completion (`bpca`, `gms`,
  `impseq`, `impseqrob`).
- **Batch correction:** native ComBat (Bioconductor sva 3.58.0; parametric,
  non-parametric, covariate-aware, and missing-value support) that removes
  technical batch effects while preserving biological signal.
- **Differential expression:** `limma`, `deqms`, `rots`, `limrots`,
  `proda`, and an ensemble (see below).

The full catalog lives in the [user guide](docs/user-guide/) and the
[method concepts](docs/concepts/) pages.

## Differential expression

mokume ships several differential-expression methods behind one interface, with
Benjamini-Hochberg (default), IHW, BKY, or Storey FDR control and fixed or
data-driven effect-size gates:

- **LimROTS** — limma moderation with a ROTS bootstrap-optimized statistic; the
  best sensitivity on MaxLFQ data.
- **DEqMS** — peptide-count-weighted eBayes; controls false positives better on
  noisier DirectLFQ data.
- **proDA** — probabilistic dropout-aware DE that models missing values as
  informative, not random.
- **limma**, **ROTS**, and a consensus **ensemble** are also wired.

LimROTS and ROTS report their own permutation-based FDR, so requesting IHW does
not overwrite it. See [docs/concepts/differential-expression.md](docs/concepts/differential-expression.md).

## TMT quantification

For TMT, `vref-median` weighs each PSM by what its scan shows about
co-isolation: the precursor purity, the reporter interference and the explained
ion current, when the QPX file carries them. How much each measure counts is
learned from the input. Samples are then centred by the ratios of the proteins,
and limma and DEqMS add the co-isolation error that all replicates of a group
share to each fold change.

On two unseen PRIDE mixtures with known ratios (PXD030340 and PXD033711, both
MS3), the share of unchanged proteins among those DEqMS reports at an adjusted
p-value of 0.05 fell from 71.8 % to 7.6 %, and the ratio error fell to 0.37 of
its value without these steps. The list is still above the nominal 5 %, and MS2
reporters were not part of that test. See the
[TMT known-ratio benchmark](benchmarks/tmt-known-ratios/) and
[quantification concepts](docs/concepts/quantification.md).

<p align="center">
  <img src="benchmarks/tmt-known-ratios/figures/unseen_steps.png" alt="Three panels: the wrong share of the DEqMS list falls from 71.8 % to 7.6 %, changed proteins found rise from 1,314 to 8,686, and the ratio error falls to 0.37, as each of the three 0.2.0 TMT steps is added" width="100%">
</p>

## AI-assisted method selection

The installable Mokume Plugin lets Codex or Claude Code inspect a protein
matrix, bind traceable benchmark evidence, and evaluate bounded normalization,
imputation, and differential-expression candidates through the Rust kernel.
For this Plugin path, the host owns the model and credentials; Mokume receives
no host API key.
Its bundled local MCP server starts automatically when the plugin is enabled.
With ground truth it ranks the five Score A metrics by benchmark mean rank;
without ground truth it reports
exploratory diagnostics without selecting a winner. See the
[Mokume Plugin guide](docs/user-guide/agentic-plugin.md).

## How it works

mokume's computation lives in one Rust kernel, shipped in the `mokume` wheel
with an in-process Python API and an installed `mokume` console command. A thin
Python periphery adds plots, reports, and TissueMap on top of the tables the
kernel writes.

The Mokume Plugin is a separate installable host bundle. It contributes a
skill, a traceable knowledge snapshot, and automatic local MCP configuration;
the MCP tools call mokume's Rust-backed matrix APIs.

The Python API and console command share one compiled kernel, so a result
computed through either interface is identical. For the full design, see
[docs/architecture.md](docs/architecture.md).

## Example: a tissue proteome atlas

A full run on real data: **PXD030304**, 228.72 million DIA-NN QPX feature rows
from 5,798 label-free runs representing 949 cancer cell lines. Native Rust
DirectLFQ writes the 9,530 × 949 protein matrix; Mokume's Python periphery reads
that result to embed the samples, inspect detection depth, score AdaTiSS tissue
specificity, and find tissue markers.

<p align="center">
  <img src="docs/assets/pxd030304_rust_overview.png" alt="Six-panel PXD030304 Rust DirectLFQ overview with PCA, t-SNE, tissue representation, detection depth, and variance panels" width="100%">
</p>

*All 949 cell lines: PCA and t-SNE by annotated tissue, tissue representation,
technical-run depth versus protein detection, detection across major tissues,
and the PCA variance profile. PC1 explains 19.5% and PC2 6.8% of the variance.*

<p align="center">
  <img src="docs/assets/pxd030304_rust_biology.png" alt="Six-panel PXD030304 tissue-specificity and marker showcase" width="100%">
</p>

*Biological panels use the 815 cell lines in the 34 tissues with at least five
samples: Wilcoxon marker profiles, AdaTiSS scores, tissue-specific protein
counts, and three marker-expression maps. The complete Rust command, renderer,
result interpretation, and numerical comparison with the previous kernel are in
[docs/examples/pxd030304-cell-lines.md](docs/examples/pxd030304-cell-lines.md).*

## Example: CPTAC UCEC total proteome

A real multi-plex TMT run on
**[PDC000125](https://pdc.cancer.gov/pdc/study/PDC000125)**: 4.13 million QPX
feature rows from 408 fractions across 17 plexes. mokume sums linear reporter
abundance, corrects sample-wide loading shifts with global-median normalization,
aligns plexes through their pooled reference channels with IRS, and applies a
65% condition-wise coverage gate. The final matrix contains 4,665 proteins
across 104 primary tumors and 49 solid-tissue normals.

<p align="center">
  <img src="docs/assets/cptac_ucec_overview.png" alt="Six-panel CPTAC UCEC Rust Mokume overview with PCA, cohort composition, completeness, detection, and variance panels" width="100%">
</p>

*The same overview grammar as the cell-line atlas: biological PCA, secondary
design structure, cohort composition, technical completeness, group-level
detection, and the PCA variance profile. PC1 explains 31.0% and PC2 explains
7.6% of the variance; the normal-only plex 17 remains visible as a study-design
limitation.*

<p align="center">
  <img src="docs/assets/cptac_ucec_performance.png" alt="Six-panel CPTAC UCEC Rust Mokume computational QC and performance figure with sample correlations, normalization, IRS, pooled-reference CV, method concordance, runtime, and memory" width="100%">
</p>

*The computational layer uses four fresh Rust runs on the same QPX input:
sample correlation, the Raw → GlobalMedian → IRS intensity trajectory, PCA
before and after IRS, pooled-reference alignment, intensity-versus-ratio effect
concordance, and a transparent single-workstation execution profile. The
timing panel is a local 24-thread measurement, not a cross-machine benchmark.*

<p align="center">
  <img src="docs/assets/cptac_ucec_biology.png" alt="Six-panel CPTAC UCEC differential-expression showcase with heatmap, volcano, MA, and representative protein panels" width="100%">
</p>

*The matching biological layer: strongest DE profiles, limma volcano and MA
plots, plus observed expression for three representative proteins. There are
611 up-regulated, 640 down-regulated, and 3,414 unchanged proteins at BH
FDR < 0.05 and |log2FC| > 0.5. The complete, copy-pasteable workflow is in
[docs/examples/cptac-ucec.md](docs/examples/cptac-ucec.md).*

## Documentation

- [Documentation home](docs/index.md)
- [Quick start](docs/quickstart.md)
- [Installation](docs/installation.md)
- [User guide](docs/user-guide/) · [Method concepts](docs/concepts/)
- [CLI & Python interfaces](docs/rust-wheel.md) · [Python API](docs/reference/python-api.md) · [Architecture](docs/architecture.md)
- [Benchmarks](benchmarks/)

## Citation

mokume is part of the [quantms](https://github.com/bigbio/quantms) ecosystem and
evolves [ibaqpy](https://github.com/bigbio/ibaqpy). Until a dedicated mokume
paper is available, please cite ibaqpy and quantms — see [CITATION.cff](CITATION.cff)
and those repositories for current citation details and DOIs.

## Credits, contributing, and license

mokume is developed by the [bigbio](https://github.com/bigbio) community as part
of the quantms ecosystem. Contributions are welcome; see
[the community guide](docs/community.md) for development setup and guidelines.

Licensed under the [MIT License](LICENSE).
