# HeLa and Human Protein Quantification Benchmark

This benchmark recomputes six protein-quantification methods with the current
Rust-backed `mokume` distribution. It uses 19 public human QPX datasets for
cross-experiment comparisons and the paired PXD007683 TMT/LFQ inputs for a
cross-technology check.

## Scope and interpretation

- Methods: piBAQ, MaxLFQ, DirectLFQ, Top3, Top10, and Sum.
- piBAQ uses the current Rust core and runtime pyOpenMS digestion. The three
  Nagaraj inputs use their experimental proteases: Trypsin, Lys-C, and Glu-C.
- Every within-dataset method comparison uses the same protein universe for
  that dataset. Each method's CV uses the samples in which that method reports
  the protein (at least three), so the samples can differ between methods.
- PXD013658.2, one of the 20 QPX inputs, has only one sample. MaxLFQ needs at least
  two samples, so the refresh leaves this dataset out of every comparison.
- CV here is descriptive sample dispersion. The datasets are heterogeneous
  public studies, so this metric must not be presented as a technical-replicate
  reproducibility ranking.
- No ground-truth abundance is available across the 19 datasets. The benchmark
  therefore reports metric-specific behavior and does not declare a global
  winner.

## Results

### Cross-experiment consistency

Mean pairwise Pearson correlations across the 19 datasets were 0.7032 for
DirectLFQ, 0.6398 for Sum, 0.6222 for MaxLFQ, 0.6190 for Top3, 0.6144 for Top10,
and 0.6119 for piBAQ. Mean pairwise Spearman correlations were 0.7001, 0.6150,
0.5927, 0.5847, 0.5669, and 0.6069, respectively.

These values measure agreement of median protein profiles after pairwise
matching. They do not measure absolute accuracy and cannot by themselves select
an optimal method.

![Cross-experiment correlation heatmap](figures/correlation_heatmap.png)

### Within-dataset sample dispersion

The original boxplot chart type is retained. Across the 21 eligible datasets,
mean CV was 0.5327 for DirectLFQ, 0.6527 for MaxLFQ, 0.7888 for Top10, 0.8314
for Top3, 0.8360 for piBAQ, and 0.8901 for Sum.

DirectLFQ normalizes samples inside its own algorithm. The other five methods
are computed from unnormalized peptide intensities, so sample loading
differences can remain in their CVs.

![CV distribution](figures/cv_distribution.png)

Because study design, sample count, and biological heterogeneity differ among
datasets, these CVs are descriptive and should be read together with the
cross-experiment and coverage results.

### PXD007683 TMT/LFQ agreement

All six methods were compared on the same 5,175 proteins. Pearson/Spearman
correlations were 0.8361/0.8446 for piBAQ, 0.8130/0.8124 for MaxLFQ,
0.8191/0.8196 for DirectLFQ, 0.7673/0.7683 for Top3, 0.7705/0.7613 for Top10,
and 0.8210/0.8218 for Sum. This is a cross-technology agreement check, not a
ground-truth recovery score.

## Reproduction

Download the public inputs described in `scripts/config.py`:

```bash
python scripts/01_download_data.py
```

Then run the current Rust refresh. Keep the work directory outside the
repository if the protein matrices should remain disposable.

```bash
python scripts/refresh_rust.py \
  --raw-dir data/raw \
  --fasta /path/to/Homo-sapiens-uniprot-reviewed.fasta \
  --work-dir /tmp/mokume-hela \
  --threads 24 \
  --force
```

The tracked results were computed at mokume commit `7b4055e` with pyOpenMS 3.4.0
and a reviewed human UniProt FASTA (SHA-256 `b205ed9970fe...`). That run used
`--threads 8`, reused cached peptide tables, and peaked at about 28 GiB of
resident memory. The largest input is PXD042233 (128 million peptide rows, 4,258
samples).

The tracked `results/` directory contains summary metrics rather than the large
protein matrices. The two existing PNG filenames and chart types are preserved.

## Data sources

The 20 QPX inputs come from the public PRIDE `ibaqpy-research` resource. The
PXD007683 MSstats inputs come from the public `quantms-benchmark-old` resource;
their exact URLs and filenames are recorded in `scripts/config.py`.
