# PXD007683 LFQ Rust Quantification Benchmark

This directory contains TMT-versus-LFQ assets, while the reproducible refresh
covers the **11-sample LFQ arm** of PXD007683. The LFQ
input is `Bigbio_data/PXD_spike_in/PXD007683_LFQ`; it is not a different
PXD007683 dataset.

The study from [Gygi's lab](https://pubs.acs.org/doi/10.1021/acs.jproteome.8b00016)
uses a constant human background and three yeast spike-in levels:

| Condition | LFQ samples | Declared yeast level |
|-----------|-------------|----------------------|
| Y10 | 3 | 10 |
| Y5 | 4 | 5 |
| Y3.3 | 4 | 3.3 (study truth: three-fold below Y10) |

The expected yeast log2 fold changes used here are 1.000 for Y10/Y5,
1.585 for Y10/Y3.3, and 0.585 for Y5/Y3.3. Human proteins provide the
unchanged-background control.

## Current Rust LFQ refresh

The refresh runs `pibaq`, `maxlfq`, `directlfq`, `sum`, `top3`, `top5`, and
`top10` through the Rust-backed `mokume.features2proteins()` API with run-level
and sample-level normalization turned off. DirectLFQ still normalizes samples
inside its own algorithm. No imputation is applied.

The `pibaq` path uses runtime pyOpenMS digestion rather than a hand-written
`iBAQ` approximation. FASTA digestion uses the installed pyOpenMS Trypsin rule;
the Rust kernel performs shared-peptide allocation, the piBAQ denominator, and
matrix construction. The refresh uses peptide lengths 7–30 amino acids and zero
missed cleavages.

### Technical reproducibility

CV is compared on the same complete protein-condition universe for every
method. A zero-filled output cell is treated as missing evidence, not a measured
zero.

| Method | Classified proteins observed | Matrix completeness | Median within-condition CV |
|--------|------------------------------|---------------------|----------------------------|
| piBAQ | 8,098 | 83.1% | 20.1% |
| MaxLFQ | 5,966 | 86.2% | 11.8% |
| DirectLFQ | 6,056 | 85.9% | 6.8% |
| Sum | 6,481 | 80.9% | 19.9% |
| Top3 | 6,481 | 80.9% | 18.0% |
| Top5 | 6,481 | 80.9% | 17.5% |
| Top10 | 6,481 | 80.9% | 16.9% |

![Median CV by method](figures/method_mean_cv_lfq.png)

![Protein-condition CV distributions](figures/method_per_p_cv_lfq.png)

DirectLFQ has the lowest CV in this LFQ design, followed by MaxLFQ, while piBAQ
has the widest human/yeast protein coverage. These measurements do not define a
global winner: piBAQ estimates abundance using a theoretical-peptide
denominator, whereas MaxLFQ and DirectLFQ target relative LFQ consistency.

### Spike-in response

Fold changes are compared on a common measurable protein universe for each
contrast. A protein must have at least two observed replicates in both groups
for every method.

![Yeast fold-change recovery](figures/fold_change_lfq.png)

The complete per-method values, including median bias and RMSE, are stored in
[`results/pxd007683_lfq_rust_fold_change.csv`](results/pxd007683_lfq_rust_fold_change.csv).
The plot reports declared spike-in recovery; it must not be interpreted as a
differential-expression or FDR benchmark.

### Peptide observation completeness

![Peptide observations by sample](figures/missing_peptides_by_sample.png)

The observed/absent counts use the union of canonical peptide sequences in the
QPX feature table. They do not represent imputed values.

## Reproduce the LFQ refresh

Install the Rust-backed distribution with plotting dependencies:

```bash
python -m pip install "mokume[analysis]"
```

From the repository root, run:

```bash
MOKUME_BIGBIO_DATA=/data/shenyufei/Bigbio_data
python benchmarks/quant-pxd007683-tmt-vs-lfq/scripts/refresh_lfq_rust.py \
  --feature "$MOKUME_BIGBIO_DATA/PXD_spike_in/PXD007683_LFQ/mokume/qpx/PXD007683.feature.parquet" \
  --sdrf "$MOKUME_BIGBIO_DATA/PXD_spike_in/PXD007683_LFQ/PXD007683_LFQ.sdrf.tsv" \
  --fasta "$MOKUME_BIGBIO_DATA/fasta/uniprotkb_proteome_HYE_UniversalContaminants.fasta" \
  --threads 24
```

The script writes the seven protein matrices to the ignored
`data/current-rust/lfq/` directory, versioned metric tables to `results/`, and
the four refreshed LFQ figures shown above to `figures/`.

## Reproduce the iBAQ comparator

`scripts/00_generate_ibaq.py` provides a benchmark-only, proteotypic-only iBAQ
baseline for comparison with piBAQ. Both its numerator and denominator exclude
peptides shared across canonical FASTA accessions. This isolates piBAQ's shared-
peptide allocation; it is not an exact MaxQuant or ibaqpy reproduction.

First create the peptide-level input without discarding shared peptides:

```bash
mokume quantify features2peptides \
  --parquet "$MOKUME_BIGBIO_DATA/PXD_spike_in/PXD007683_LFQ/qpx/PXD007683_LFQ.feature.parquet" \
  --sdrf "$MOKUME_BIGBIO_DATA/PXD_spike_in/PXD007683_LFQ/PXD007683_LFQ.sdrf.tsv" \
  --output /tmp/PXD007683-LFQ-peptides.parquet \
  --keep-shared-peptides \
  --run-normalization none \
  --sample-normalization none \
  --save-parquet
```

Then generate the baseline, its peptide-assignment audit, and a provenance JSON
containing input/output checksums, digest parameters, row counts, and runtime
versions:

```bash
python benchmarks/quant-pxd007683-tmt-vs-lfq/scripts/00_generate_ibaq.py \
  --lfq-peptides /tmp/PXD007683-LFQ-peptides.parquet \
  --fasta "$MOKUME_BIGBIO_DATA/fasta/uniprotkb_proteome_HYE_UniversalContaminants.fasta" \
  --output-dir /tmp/PXD007683-proteotypic-ibaq
```

## Archived Python workflow

The local input used for the Rust refresh does not contain the TMT arm. The
tracked TMT plots, cross-technology plots, MaxQuant-iBAQ comparison,
`results/BENCHMARK_REPORT.md`, and the result tables below come from an earlier
Python workflow (`scripts/run_benchmark.py` and `scripts/01_*.py` to
`scripts/12_*.py`). They are kept as a historical record. They are not a rerun
TMT-versus-LFQ comparison and are not evidence about the current methods.

| Result tables | Workflow commit |
|---|---|
| `cross_technology_*.csv`, `fold_change_data.csv`, `fold_change_metrics.csv`, `imputation_benchmark.csv`, `preprocessing_filters.csv`, `stability_metrics.csv`, `tmm_benchmark.csv`, `variance_decomposition.csv` | `2ba61e0` |
| `normalization_grid.csv`, `optimal_pipeline.csv`, `quant_norm_interaction.csv` | `f400045` |

Three problems limit what these files show:

- **Method identity.** In `2ba61e0`, the Python `maxlfq` quantifier delegated
  to DirectLFQ whenever the `directlfq` package was installed. Its built-in path
  shifted peptide traces onto a reference peptide by their median difference
  and took the per-sample median, without solving MaxLFQ pairwise ratios. The
  intermediate matrices and their environment were not committed, so the
  `maxlfq` rows cannot be attributed to MaxLFQ. This includes the MaxLFQ
  recommendations in `results/BENCHMARK_REPORT.md`.
- **Filters not applied.** `scripts/12_optimal_pipeline.py` loads
  already-quantified matrices for `directlfq`, `maxlfq`, and `ibaq` and records
  `filters_applied=False`. The `min_unique_peptides`, `min_length`, and
  `max_missed_cleavages` values on those rows of `results/optimal_pipeline.csv`
  were not applied, so rows such as `best_cv` and `best_rmse` do not measure
  those filters.
- **Current package.** The scripts call the Python implementation that has
  since been removed. For example, `scripts/01_grid_search_methods.py` calls
  `mokume.peptides2protein(method=...)` and reads Parquet output, while the
  current call takes `quant_method` and writes TSV. The script skips a method
  whose call fails instead of stopping.

Use the Rust LFQ refresh above for current results.

Large source data are not committed. Public processed-data locations remain:

- [PXD007683-LFQ](https://ftp.pride.ebi.ac.uk/pub/databases/pride/resources/proteomes/quantms-benchmark/PXD007683-LFQ/)
- [PXD007683-TMT](https://ftp.pride.ebi.ac.uk/pub/databases/pride/resources/proteomes/quantms-benchmark/PXD007683-TMT/)
