# User Guide

This section covers the practical usage of each mokume command. `mokume`
installs a single console command backed by the compiled `mokume._mokume` Rust
extension and its Python periphery. Compute commands run the Rust kernel
in-process; plotting, reporting, and TissueMap commands route to the periphery.

## Rust-native compute commands

The console command exposes exactly four compute subcommands. Each can also be
driven through a thin keyword wrapper (`mokume.<command>(**kwargs)`) or with an
explicit argument list (`mokume.run([...])`).

### [features2proteins: Unified Pipeline](features2proteins.md)

The recommended entry point. Takes raw feature data and produces a protein quantification matrix in one step, with optional normalization, batch correction, IRS, imputation, and differential expression.

### [features2peptides: Peptide Normalization](features2peptides.md)

Normalizes and filters feature-level data into peptide intensities. Use this when you need fine-grained control over the normalization step before quantification.

### [peptides2protein: Protein Quantification](peptides2protein.md)

Quantifies proteins from normalized peptide data. Supports piBAQ (with TPA and ProteomicRuler), TopN, MaxLFQ, DirectLFQ, and Sum.

### [correct-batches: Batch Correction](batch-correct.md)

Standalone batch correction for already-quantified protein data. Combines multiple files and applies native Rust ComBat (checked against Bioconductor sva) correction.

## Python periphery commands

The same `mokume` console command exposes `plot` (`pca`, `tsne`, `de`,
`profile`), `interactive-report`, and `tissuemap`. Plotting and reporting
consume kernel tables, while TissueMap derives its downstream atlas from QPX
data (calling the Rust kernel for ComBat and imputation). Install the relevant
extra (`analysis`, `tissuemap`, or `all`) to pull in their libraries.
The top-level Python wrappers are available for scripts. Evidence-bound
method selection is available through the
[Mokume Plugin](agentic-plugin.md), which uses `mokume[plugin]` and the
deterministic recommendation service.
