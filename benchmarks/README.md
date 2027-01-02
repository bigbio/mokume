# Mokume Benchmarks

Benchmarking studies for mokume protein quantification methods.

## Available Benchmarks

- [quant-hela-method-comparison](./quant-hela-method-comparison/) compares six
  current Rust quantification methods across 19 human datasets and the paired
  PXD007683 TMT/LFQ inputs. It reports metric-specific behavior without a
  ground-truth winner.
- [batch-quartet-multilab](./batch-quartet-multilab/) evaluates four current
  Rust quantification methods and native Rust ComBat on the 72-sample Quartet
  design. Batch diagnostics use a matched 53-protein universe; coverage is
  reported separately.
- [tmt-known-ratios](./tmt-known-ratios/) measures TMT `vref-median` and the
  DE test after it on mixtures with known ratios. On two unseen PRIDE samples
  the wrong share of the DEqMS list at an adjusted p-value of 0.05 fell from
  71.8 % to 7.6 % with the three 0.2.0 TMT steps.
- [quant-pxd007683-tmt-vs-lfq](./quant-pxd007683-tmt-vs-lfq/) is the PXD007683
  spike-in benchmark. Its current refresh covers the LFQ arm: median CV on the
  common universe is 6.8% for DirectLFQ and 11.8% for MaxLFQ. Coverage depends
  on each method's peptide filter.

## Quick Summary

### quant-hela-method-comparison

Evaluates piBAQ, MaxLFQ, DirectLFQ, Top3, Top10, and Sum across 19 public human
datasets. The paired PXD007683 TMT/LFQ check uses 5,175 common proteins. CV is
descriptive sample dispersion, not a technical-replicate ranking.

### batch-quartet-multilab

Benchmarks piBAQ, MaxLFQ, DirectLFQ, Top3, and native Rust ComBat across four
laboratories, six acquisition/lab batches, and 72 samples. ComBat improves all
four matched-universe diagnostics; no single method is ranked across coverage
and batch metrics.

### quant-pxd007683-tmt-vs-lfq

Recomputes the 11-sample PXD007683 LFQ arm with the current Rust kernel.

- **Methods:** piBAQ, MaxLFQ, DirectLFQ, Sum, Top3, Top5, and Top10
- **Scope:** LFQ was refreshed; the checked-in TMT and cross-technology assets were not regenerated in that run
- **Interpretation:** CV, coverage, and spike-in recovery are reported separately; no global winner is inferred from CV alone

## Running Benchmarks

```bash
pip install "mokume[analysis]" duckdb pyarrow  # Rust kernel, plotting, and table input
cd benchmarks/<benchmark-name>
# Follow the input paths and entry point documented in that benchmark's README.
```

Quantification calls go through the Rust kernel via `mokume.peptides2protein()` /
`mokume.features2proteins()` (file-based, in-process through PyO3). Normalization,
imputation, and filter benchmarks that test individual components use numpy / scipy
/ scikit-learn directly (the Rust kernel bundles these internally but does not
expose them as standalone Python APIs).

## Data Policy

Large data files (>50MB) are **NOT** committed to git. Each benchmark README documents data sources and download scripts.

## Benchmark Structure

```
benchmarks/<benchmark-name>/
├── README.md           # Overview, results, methodology (expandable)
├── scripts/            # Benchmark scripts
├── data/               # GIT-IGNORED: large data files
├── results/            # Versioned metric tables; each benchmark documents provenance
└── figures/            # PNG visualizations
```
