# CLI Reference

The `mokume` console command is installed by the Rust-backed wheel. Native
quantification commands live under `mokume quantify`; optional Python periphery
workflows provide TissueMap, plots, and interactive reports. Most users start
with `mokume quantify features2proteins`.
Use `mokume --help` or `mokume help <COMMAND> [SUBCOMMAND]` for details.

In generated help, angle brackets name a value that follows an option; they are
not typed literally. For example, `--output <FILE>` expects one file path, while
`--de-contrast <GROUP_A> <GROUP_B>` expects two condition labels.

The compute flag surface below is single-sourced in Rust and shared with the
wheel's thin Python API. Periphery commands dispatch to modules packaged in the
same wheel and state their required extra in root help.

!!! note "One CLI, two implementation layers"
    `quantify features2proteins`, `quantify features2peptides`,
    `quantify peptides2protein`, `quantify features2sites`, and `correct-batches` run
    in the Rust kernel.
    `tissuemap`, `plot`, and `interactive-report` run in the wheel's Python periphery.
    Plotting and reporting consume kernel tables; TissueMap performs its
    documented downstream analysis from QPX data.

## features2proteins

The unified pipeline: features to protein quantification in one step.

```bash
mokume quantify features2proteins [OPTIONS]
```

### Input & Output

| Option | Default | Description |
|--------|---------|-------------|
| `-p/--parquet` | none | Input quantms.io/QPX feature parquet; pair it with `--psm` for `spectral-count` |
| `--msstats` | none | Input MSstats CSV; mutually exclusive with QPX inputs and requires `--sdrf` |
| `--psm` | none | PSM-level QPX parquet for `spectral-count`; requires matching `--parquet` and `--sdrf` |
| `-o/--output` | required | Output protein intensities CSV |

The output schema is fixed: the protein identifier column is `ProteinName`.
There is no alternate output-format switch.

Provide `--parquet`, `--msstats`, or the paired `--psm` and `--parquet` inputs.
The paired QPX inputs are used only by true `spectral-count` and require SDRF.
MSstats input requires
`ProteinName`, `PeptideSequence`, `Intensity`, `Charge` or `PrecursorCharge`,
and `Run` or `Reference`; isobaric data also requires `Channel`. If both
`Run` and `Reference` are present, `Reference` names the data file, because
quantms writes `Run` as a design index. Ratio quantification requires
PSM-level QPX evidence and does not accept MSstats feature tables.

### Metadata & Filtering

| Option | Default | Description |
|--------|---------|-------------|
| `-s/--sdrf` | none | SDRF file for sample metadata; conflicts with `--run` |
| `--run` | none | QPX run.parquet sample mapping; conflicts with `--sdrf` |
| `--min-aa` | 7 | Minimum amino acid length |
| `--filter-protein-fdr` | none | Keep protein groups whose best QPX `pg_global_qvalue` is `<=` this value (e.g. `0.01`); requires QPX `--parquet` input with a populated `pg_global_qvalue`; not available for `spectral-count` |
| `--transferred-features` | keep | `drop` removes QPX features without an identification in their own run before normalization and quantification; see the rules below |
| `--transferred-weight` | off | Weight in (0, 1] of QPX features without an identification in their own run: MaxLFQ takes weighted pair medians and `top<N>` takes identified peptides first (MaxLFQ and `top<N>` only) |
| `--min-unique` | 0 | Opt-in filter: keep a protein/sample cell only with at least N distinct peptides. 0 keeps every cell; a cell always has at least one peptide, so 1 keeps the same cells as 0. piBAQ rejects this option |
| `--shared-peptides` | drop | Shared feature rows (`unique = false`, except QPX peptides unique to their protein group, see [features2proteins](../user-guide/features2proteins.md#unique-peptides)): `drop` leaves them out, `razor` counts each for the protein group in its own row. Not for piBAQ (see `--pibaq-shared`) or `spectral-count`; `razor` requires QPX `--parquet` input |
| `--keep-contaminants` | off | Keep contaminants (a group is a contaminant only if all its accessions are); rows marked `is_decoy=true` are always removed |

For `--transferred-features drop` and `--transferred-weight`,
`identification_type=transferred` marks a transfer. Rows without a type use
`id_run_file_name`: null or another run marks a transfer. QPX input must have
at least one of those columns. Removing every feature is an error. `drop` is
unavailable for MSstats input and `spectral-count`; explicit `keep` is accepted
and has no effect there. `--transferred-weight` keeps the transferred features,
so it cannot be combined with `drop`, and it is unavailable for MSstats input.

### Quantification

| Option | Default | Description |
|--------|---------|-------------|
| `--quant-method` | `maxlfq` | Method: maxlfq, directlfq, pibaq, `top<N>`, sum, median, ratio, vref-median, abd, intensity, peptide-count, spectral-count |
| `--maxlfq-min-ratio-count` | `2` | Minimum shared peptide species per sample pair (MaxLFQ only) |
| `--stabilize` | off | Enable overlap-dependent large-ratio stabilization (MaxLFQ only; may worsen some ratios) |
| `-f/--fasta` | none | FASTA file (required for piBAQ) |
| `-t/--threads` | auto | Shared Rust worker count for all methods, including DirectLFQ |
| `--directlfq-min-nonan` | 1 | Min non-NaN values for DirectLFQ |
| `--directlfq-num-samples-quadratic` | 50 | Maximum samples in DirectLFQ's quadratic global-alignment subset |
| `--directlfq-no-sample-normalization` | off | Skip DirectLFQ's global sample normalization (directlfq `deactivate_normalization`) |
| `--pibaq-enzyme` | `Trypsin` | Protease name from the installed pyOpenMS catalog |
| `--pibaq-max-aa` | 30 | Maximum theoretical peptide length |
| `--pibaq-missed-cleavages` | 0 | Missed cleavages in the theoretical digest |
| `--pibaq-min-shared` | 2 | Minimum shared peptides for automatic family discovery |
| `--pibaq-families` | none | YAML file with explicit family overrides |
| `--pibaq-min-anchors` | 1 | Minimum unique-peptide anchors (in the dataset) for a family to have member-level evidence |
| `--pibaq-shared` | `unique` | Shared-peptide handling: `unique` (member values from unique peptides only), `stable-ratio` (unique peptides plus shared signal split by cross-sample member ratios), `proportional` (legacy per-sample split) |
| `--pibaq-family-rows` | `family-only` | Family-level rows (`A;B;C`): `family-only` (families with no unique-peptide evidence), `all`, `none`; `none` with `proportional` |
| `--pibaq-evidence` | none | Write a per-row TSV side-car: row type, family, evidence class, theoretical/observed unique and shared peptide counts |

!!! note "Write the N in the method name: `--quant-method top<N>`"
    TopN quantification takes its N from the method name — `--quant-method top3`,
    `top5`, `top10`, and so on for any N ≥ 1.

### Normalization

| Option | Default | Description |
|--------|---------|-------------|
| `--run-normalization` | method-dependent | Run-level: median, mean, max, global, max-min, iqr, none |
| `--sample-normalization` | method-dependent | Sample-level: global-median, condition-median, hierarchical, quantile, median-center, mean-center, rlr, loess, tmm, none |
| `--normalization-proteins` | none | Protein-ID file for applicable intensity normalizers; unavailable for directlfq, ratio, peptide-count, and spectral-count |
| `--protein-median-center` | off; on for `vref-median` without `--sample-normalization` and `--normalization-proteins` | After aggregation and IRS, scale each sample so that the median log2 ratio of its proteins to their mean over the samples is 0; unavailable for peptide-count and spectral-count |

DirectLFQ and Ratio manage normalization internally. `peptide-count` and
`spectral-count` count evidence identities and do not use intensity
normalization. All four therefore default both normalization layers to `none`;
passing a non-`none` value is rejected. Other methods default to `median` /
`global-median`, except that the sample normalization of MaxLFQ, `top<N>`,
`sum` and `median` defaults to `hierarchical` (`global-median` when
`--normalization-proteins` is given): the median of a sample's detected features
moves with detection depth, match-between-runs transfers and spike-in
composition, while hierarchical alignment compares the peptides that samples share.
`vref-median` accepts only `global-median`, `condition-median` or `none` as
sample normalization, because it centres every PSM on its own channels before
aggregating. Without `--sample-normalization` and `--normalization-proteins` it
uses `none` and centres the protein values instead (`--protein-median-center`).

### IRS (Multi-Plex TMT)

| Option | Default | Description |
|--------|---------|-------------|
| `--irs` | off | Enable IRS normalization; unavailable for peptide-count and spectral-count |
| `--irs-reference-sample` | auto | Reference sample name; repeat for multiple samples |
| `--irs-sdrf-column` | auto | SDRF column for reference detection |
| `--irs-sdrf-value` | auto | Value indicating a reference sample; repeat for multiple values |
| `--irs-reference-regex` | `pool\|powder\|ref\|reference\|bridge` | Regex for reference auto-detection |
| `--irs-stat` | `median` | Plex reference statistic: median or mean |
| `--irs-remove-reference` | off | Remove reference samples from output |
| `--irs-plex-column` | auto | SDRF column naming the plex; ratio reads it for each SDRF row (channel), IRS for each `source name`, which then needs one value (default: from the data files) |
| `--irs-missing-reference` | `keep` (IRS), fail (Ratio) | A protein with values but no reference value in a plex: `keep` (leave that plex unscaled), `drop` (remove those values), `plex-median` (scale by the plex's median IRS factor). Ratio accepts only `drop`, which warns and leaves out plexes without a measured reference. It still fails when samples have data but no plex has both a sample and a reference sample with data. |

### TMT reporter corrections

Applied to each QPX feature row (all reporter channels of one PSM/feature) before
normalization and quantification. Label-free rows are untouched.

| Option | Default | Description |
|--------|---------|-------------|
| `--tmt-row-merge` | `max` | Repeated rows of one peptidoform/charge in one plex (several PSMs, fractions): `max` takes the maximum per channel independently (with `--quant-method ratio`, `--ratio-fraction-merge` merges them instead); `best-row` keeps the row with the highest reporter sum, so its channels come from one spectrum; rows tied at that sum are all kept and merged as repeated rows |
| `--tmt-impurity` | none | Isotope-impurity table for reporter correction; rejected when companion QPX provenance declares `isotope_corrected=true` |
| `--tmt-interference-floor` | none | Subtract an additive co-isolation floor: a fraction (e.g. `0.05`) or `auto` (estimated per plex) |
| `--tmt-floor-quantile` | 0.01 | Ratio quantile used by `--tmt-interference-floor auto` |

`max` picks the noisiest maximum in low channels when an ion is quantified in
several spectra, which compresses ratios; `best-row` is the MSstatsTMT-style
choice. The impurity table has one line per channel with the percentages
leaking to the channels 2 and 1 Da lighter and 1 and 2 Da heavier (the lot's
certificate of analysis), e.g.

```text
channel  -2   -1    +1    +2
126      0.0  0.0   5.09  0.0
127N     0.0  0.25  5.27  0.0
```

Fields may be separated by tabs, spaces, commas or semicolons. Lines that do
not start with a channel name (such as the header) are skipped; every channel
line needs exactly four numbers, otherwise the table is rejected.

Before applying `--tmt-impurity`, Mokume checks the sibling
`<prefix>.provenance.parquet` for `<prefix>.feature.parquet`. If any tool step
has a `parameters` entry `isotope_corrected=true`, the command fails and names
the provenance file and tool: another correction would subtract impurities
twice. A value of `false`, an absent key, or a missing provenance file leaves
correction enabled.

A reporter channel at or below 1e-6 of the largest channel of its row counts as
empty, after `--tmt-impurity` and when a QPX file is read: the least squares of
an isotope correction leaves about 1e-16 of the row where a channel had no
signal. MS1 labels such as SILAC and the runs of a label-free feature are read as
they are.

Channel names may carry a `TMT` prefix; `N`/`C` channels leak into the next
channel of the same type (126 counts as `C`). With
`--tmt-interference-floor`, each channel `c` of a row becomes
`(I_c - f * m * L_c) / (1 - f)`, where `m` is the loading-adjusted row mean and
`L_c` the plex's median channel loading, and is kept at or above
`0.01 * m * L_c`. This assumes co-isolated signal is spread over the channels
like the plex loading and scales with the row's own intensity (a constant
precursor purity of `1 - f`). `auto` sets `f` per plex to the
`--tmt-floor-quantile` of loading-adjusted channel ratios in the more intense
half of complete rows.

These options work on QPX feature rows, which hold every reporter channel of a
spectrum; they are rejected with `--msstats` input, whose rows hold one channel
each.

IRS options require `--irs` and an SDRF; the reference selectors and
`--irs-plex-column` also serve `--quant-method ratio`, which takes them without
`--irs`. Reference detection must find usable
reference samples and plex assignments; otherwise the command fails. IRS is
rejected for `peptide-count` and `spectral-count` because scaling count evidence
would no longer represent an integer evidence count.

### Matrix QC and Coverage Filter

| Option | Default | Description |
|--------|---------|-------------|
| `--min-sample-correlation` | none | Drop samples whose mean pairwise Pearson correlation to same-condition peers is below the threshold; uses pairwise-complete log2 protein intensities and requires SDRF metadata |
| `--coverage-threshold` | none | Min fraction of non-missing values per condition |

### Ratio Quantification

| Option | Default | Description |
|--------|---------|-------------|
| `--ratio-fraction-merge` | `mean` | How Ratio merges the runs of a sample in a plex: `mean` averages their positive intensities, `max` keeps the maximum within each technical replicate and averages across replicates |
| `--ratio-normalization` | `none` | `median` subtracts the median peptide log2 ratio of each sample in each plex before the protein median |

Ratio takes its reference samples from `--irs-reference-sample`,
`--irs-sdrf-column` with `--irs-sdrf-value`, `--irs-reference-regex`, or
`characteristics[pooled sample]`, and its plexes from `--irs-plex-column`,
without `--irs`. `--irs-sdrf-value` makes a sample a reference only in the
plexes of its matching rows, and `--tmt-row-merge best-row` and
`--tmt-interference-floor` use the same plexes, grouping the data files whose channels are in the same set of plexes. A reference sample must be a `source name` in the SDRF; every
channel with data needs a plex, and every plex with data needs a reference
sample with data. A sample measured in several plexes, such as a label swap that
keeps its names, takes for each peptide the median of its ratios in those
plexes; see
[Ratio Quantification for SILAC](../user-guide/features2proteins.md#ratio-quantification-for-silac).
`--irs-missing-reference drop` warns and leaves out samples in plexes without
a measured reference. The run still fails when samples have data but no plex
has both a sample and a reference sample with data, or when every sample with
data is a reference sample.

### Batch Correction

| Option | Default | Description |
|--------|---------|-------------|
| `--batch-correction` | off | Enable ComBat batch correction |
| `--batch-method` | `sample-prefix` | Detection method: sample-prefix or column |
| `--batch-column` | none | SDRF column used when `--batch-method=column` |
| `--batch-covariate` | none | SDRF column to preserve; repeat for multiple columns |
| `--batch-nonparametric` | off | Use non-parametric ComBat instead of the parametric default |
| `--batch-mean-only` | off | Only adjust batch means |
| `--batch-ref` | none | Original sample-prefix or SDRF-column batch label |

ComBat is a native Rust implementation, checked against Bioconductor sva 3.58.0
(within 1e-9; covariate / non-parametric / `ref_batch` / `mean_only`
paths included). Numeric covariates keep their values, while nominal covariates
use k-1 one-hot indicators. It runs on proteins with no missing cells; the rest
are kept uncorrected. Invalid batch layouts and an empty complete-protein subset
are errors rather than successful uncorrected outputs.

### Imputation

| Option | Default | Description |
|--------|---------|-------------|
| `--impute-method` | none | Select an imputation method |
| `--impute-quantile` | 0.01 | Quantile for MinProb/MinDet |
| `--impute-tune-sigma` | 1.0 | MinProb/QRILC multiplier of the fitted standard deviation |
| `--impute-seed` | 42 | Seed of the MinProb/QRILC draws |
| `--impute-n-neighbors` | 5 | Number of neighbours for KNN/SeqKNN |

The `zero` method fills missing cells with 0 on the log2 scale. The fill is 1 in
a linear output matrix and 0 in a matrix already on the log2 scale.

Imputation runs in log2 space (linear intensities are transformed before imputation and back to linear afterwards; `abd` values are already log2, and `ratio` quantification rejects imputation) so that censored-aware methods like MinProb/MinDet/QRILC behave correctly. The imputation step is applied after coverage filtering and before batch correction in the pipeline.

### Differential Expression

| Option | Default | Description |
|--------|---------|-------------|
| `--de-contrast` | — | Two condition labels; repeat for multiple contrasts |
| `--de-contrast-file` | — | TSV file with columns `group1`, `group2` |
| `--de-method` | `auto` | Method: auto, limrots, limma, deqms, proda, rots, ensemble |
| `--de-covariate` | none | SDRF column added to the limma/DEqMS design; repeat for several columns |
| `--de-block` | none | SDRF column whose levels are random blocks (e.g. the subject) in the limma/DEqMS design |
| `--de-precision-weights` | off | Weight DEqMS by each cell's MaxLFQ/DirectLFQ quantification precision |
| `--de-ensemble-method` | `limrots`, `deqms`, `proda` | Ensemble member; repeat to override the defaults |
| `--de-ensemble-min-k` | 2 | Minimum ensemble members that must agree on direction |
| `--de-log2fc` | 0.5 | Minimum absolute log2 fold change, or `auto` for the data-driven mixture gate |
| `--de-effect-size-gate` | none | Explicit data-driven gate: mixture or null-quantile; a numeric log2FC value is its fallback |
| `--de-fdr` | 0.05 | Maximum FDR threshold |
| `--de-fdr-method` | `bh` | FDR correction: bh, ihw, bky, or storey |
| `--de-output` | required for DE | DE results file; with multiple contrasts each is written as `<stem>_<A-B>.<ext>` |

Any DE option enables differential expression. At least one contrast and an
output path must be supplied, so a completed calculation cannot be discarded.
Inline and file contrasts can be combined.

`--de-method auto` selects `deqms` for `directlfq` quantification and `limrots`
for other quantification methods. LimROTS needs a complete matrix, so `auto`
selects `deqms` when the protein matrix has missing values (for example, without
imputation). All methods run in the native Rust kernel —
no R or rpy2 required. ROTS and LimROTS retain permutation FDR and therefore
reject alternative `--de-fdr-method` values. Deterministic methods (limma /
deqms) are cell-exact against frozen Python-generated compatibility output;
RNG/optimizer-driven methods (rots / limrots / proda) match log2 fold change
cell-exactly and p-values at rank level.

`--de-covariate` fits limma or DEqMS on a fixed-effects design
(`~0 + condition + covariates`): all samples with a condition enter one fit, and
each contrast compares two condition coefficients, as limma's `lmFit` and
`contrasts.fit` do. A column whose values all parse as numbers is a numeric
covariate; any other column is categorical. For a paired design, pass the
subject column. Values are looked up like the conditions (source name, then data
file). A constant, missing, or confounded covariate is rejected. With covariates
`auto` selects `deqms`, and the other methods reject the option. Without
covariates each contrast keeps the two-group fit on its own samples.

A sample whose factor value is `not applicable` or `not available`, as on an
empty TMT channel, has no condition and stays out of the fit, also with
`--de-block`.

`--de-block` treats the levels of an SDRF column as random blocks of that
design, as limma's `duplicateCorrelation` and `lmFit(block =, correlation =)`
do: one intra-block correlation is estimated from all proteins and design
samples, and every contrast uses the generalized least-squares fit. Use it for
repeated measures of a subject or for technical replicates nested in biological
replicates; it combines with `--de-covariate`. Blocks of one sample each, or a
block column already in the fixed design, give a zero correlation with a
warning, as in limma. The same method rules as for covariates apply.

`--de-precision-weights` weights each protein value in DEqMS by its
quantification precision, estimated from the residuals of the protein's ions
around its MaxLFQ or DirectLFQ profile. It requires `--quant-method maxlfq` or
`directlfq` and `--de-method deqms` (`auto` resolves to DEqMS only for
DirectLFQ), and does not combine with `--de-covariate`, `--de-block`, or an
ensemble. See [Differential Expression
concepts](../concepts/differential-expression.md#precision-weights).

`--de-method ensemble` runs each member method on the same contrast and combines the per-protein verdicts via top-k consensus: a protein is called UP/DOWN only when at least `--de-ensemble-min-k` members agree on direction and the Cauchy-combined p-value passes the FDR threshold. Eligible non-ROTS members use the requested correction; ROTS and LimROTS retain their native permutation FDR. The Cauchy-combined p-values use BH by default, with BKY or Storey applied when requested and reliable; IHW remains a member-level correction because the combined rows have no IHW covariate. The default members are `limrots`, `deqms`, and `proda`; on a contrast with missing values they run `limma` in place of `limrots`, because LimROTS needs a complete matrix. An explicit `--de-ensemble-method limrots` member still needs a complete matrix.

### Plots & Reports

`features2proteins` is pure compute and writes no figures. The kernel emits the protein-matrix CSV and (with `--de-output`) one DE result CSV per contrast; render plots and HTML reports from those CSVs with the wheel periphery:

```bash
# PCA from the protein matrix (analysis extra)
mokume plot pca --protein-matrix proteins.csv \
    --sdrf experiment.sdrf.tsv --output pca.pdf

# DE volcano / heatmap from the kernel CSVs (analysis extra)
mokume plot de --protein-matrix proteins.csv --outdir plots \
    --sdrf experiment.sdrf.tsv --volcano --heatmap \
    --contrast c1 A B de.csv

# Interactive HTML report (analysis extra)
mokume interactive-report --protein-matrix proteins.csv \
    --sdrf experiment.sdrf.tsv --output report.html \
    --contrast c1 A B de.csv
```

`plot de --ma` adds mean-log2-intensity versus log2FC plots (`ma_<key>.png`).
`--protein-groups FILE` reads a TSV with `ProteinName` and `group` columns.
Repeat `--expected-log2fc KEY GROUP VALUE` for contrast-specific composition
reference lines; both require `--ma`. Unknown contrasts or groups fail.
Multiple contrasts also produce `upset_significant.png`; `--highlight-protein`
adds a cross-contrast fold-change plot and no longer requires `--volcano` in
that case.

```bash
mokume plot profile -p proteins.csv --peptides peptides.csv \
    -s experiment.sdrf.tsv --protein P00549 --protein P12345 -o profiles
```

`plot profile` writes one PNG per protein, with peptide trajectories in gray and
the protein summary in the main color. Use `--log2` when the protein matrix is
already log2. Peptide intensities are still log2-transformed.
`interactive-report --peptides FILE`
adds the same profile to its selected-protein view. Conditions come from SDRF,
including for four-column peptide exports.

Pass `--help` to any command for the full flag set.

### Export

| Option | Default | Description |
|--------|---------|-------------|
| `--export-peptides` | none | Export normalized peptides (not supported with DirectLFQ) |
| `--export-unnormalized-peptides` | none | Export the same peptide rows before sample normalization, after run normalization and feature filtering |
| `--export-unimputed` | none | Export the protein matrix after IRS and sample/coverage filtering, before imputation; requires `--impute-method` |
| `--export-ions` | none | Export normalized ions (DirectLFQ only) |
| `--export-precision` | none | Export each cell's quantification precision in the protein matrix's layout (MaxLFQ/DirectLFQ only) |

MaxLFQ peptide export supports quantile and hierarchical sample normalization.
It sums the normalized modification/charge species into canonical peptide rows.
Both peptide exports have identical keys and columns: dataset-level normalization
uses `ProteinName,PeptideCanonical,SampleID,NormIntensity`; other configurations
also include `BioReplicate` and `Condition`. DirectLFQ, Ratio and SpectralCount
reject peptide export. piBAQ still rejects peptide export with dataset-level
sample normalization.

### Runtime Resource Controls

| Option | Default | Description |
|--------|---------|-------------|
| `-t/--threads` | Rayon default | Size the Rayon thread pool used by parallel Rust sections |
| `--memory` | none | Cross-platform soft process resident-memory budget, such as `512MB` or `1GB`; reduces QPX batch size/read-ahead and fails when a checkpoint observes usage above the budget |

`--memory` is a planner and runtime guard, not an operating-system hard limit.
The Rust pipeline checks resident memory at startup, after decoded input
batches, and between major phases. It reads RSS on Unix-like systems and the
process Working Set on Windows. A batch may transiently cross the requested
value, and dataset-sized aggregation state is not spilled to disk; if that
state no longer fits, the command exits with an explicit error instead of
continuing to grow unchecked. The smaller synchronous batches may reduce
throughput. Use systemd/cgroup, SLURM, Windows Job Objects, or container limits
when the process must never exceed a hard ceiling.

The Rust path does not expose DuckDB-specific resource options because it does
not use DuckDB.
For piBAQ, runtime pyOpenMS FASTA digestion happens before dispatch to the Rust
pipeline and therefore lies outside this soft budget.

---

## features2peptides

Feature-level to peptide-level normalization.

```bash
mokume quantify features2peptides [OPTIONS]
```

### Core Options

| Option | Default | Description |
|--------|---------|-------------|
| `-p/--parquet` | required | Input parquet file |
| `-s/--sdrf` | none | SDRF file for metadata; conflicts with `--run` |
| `--run` | none | QPX run.parquet sample mapping; conflicts with `--sdrf` |
| `-o/--output` | required | Output peptide intensity file |
| `--min-aa` | 7 | Minimum amino acid length |
| `--min-unique` | 0 | Opt-in filter: minimum distinct peptides per protein/sample (0 = no filtering) |
| `--keep-shared-peptides` | off | Keep shared/non-unique peptides and skip the unique-peptide gate |
| `--remove-ids` | none | File with protein IDs to exclude |
| `--remove-decoy-contaminants` | off | Remove decoys and contaminants |
| `--remove-low-frequency-peptides` | off | Remove peptides in <20% of samples |

### Normalization

| Option | Default | Description |
|--------|---------|-------------|
| `--run-normalization` | `median` | Feature normalization: median, mean, max, global, max-min, iqr, none |
| `--sample-normalization` | `global-median` | Sample normalization: global-median, condition-median, none |
| `--skip-normalization` | off | Skip all normalization |
| `--log2` | off | Log2 transform output |
| `--save-parquet` | off | Save output as parquet |

Dataset-level sample normalizers are not accepted by `features2peptides`; run
them through `features2proteins`, where the full matrix exists.

### TMT / ITRAQ

| Option | Default | Description |
|--------|---------|-------------|
| `--irs-channel` | none | Explicit pooled/reference channel label |
| `--irs-autodetect-regex` | none | Regex to detect pooled samples from SDRF |
| `--irs-stat` | `median` | IRS per-run statistic |
| `--irs-scope` | `global` | IRS scaling scope: global, by-mixture, or two-stage |
| `--aggregation-level` | `sample` | Aggregate at sample or run level |

!!! note "Channel-based IRS in `features2peptides`"
    Choose exactly one of `--irs-channel` and `--irs-autodetect-regex`.
    Autodetection requires an SDRF and must match a reference channel; a
    requested channel must produce scaling factors. `--skip-normalization`
    conflicts with IRS. SDRF-driven multi-plex IRS is also available in
    `features2proteins` (`--irs` with repeated `--irs-reference-sample` /
    `--irs-sdrf-column`).

### Filter Configuration

| Option | Default | Description |
|--------|---------|-------------|
| `--filter-config` | none | YAML/JSON filter configuration file |
| `--generate-filter-config` | none | Generate example config and exit |
| `--filter-min-intensity` | none | Min intensity threshold (override) |
| `--filter-cv-threshold` | none | Max CV across replicates (override) |
| `--filter-charge-state` | none | Charge state override; repeat for multiple states |
| `--filter-max-missed-cleavages` | none | Max missed cleavages (override) |
| `--filter-peptide-fdr` | none | Max QPX peptide q-value (override) |
| `--filter-score NAME=THRESHOLD` | none | Named QPX score threshold; direction comes from `higher_better`, or from the `qpx.struct_lists` footer for struct scores; typed `peptide_qvalue`/`precursor_qvalue`/`global_qvalue` columns take precedence, including partial nulls; a file without `additional_scores`, or whose fixed layout lacks the `qvalue`, `pg_qvalue` or `parent_ion_fraction` score, reads the `precursor_qvalue`, `pg_global_qvalue` or `parent_ion_fraction` column, where QPX 1.4 keeps them for Spectronaut and Proteome Discoverer |
| `--filter-exclude-modification` | none | Modification name or accession to exclude, compared case-insensitively with the `name` and `accession` of the QPX `modifications` list when present; repeat for multiple values |
| `--filter-protein-fdr` | none | Max QPX protein-group q-value (override) |
| `--filter-min-features` | none | Min features per run (override) |
| `--filter-max-missing-rate` | none | Max missing feature fraction per technical run (override) |

Only implemented filters appear in the generated example. FDR filtering is
disabled by default and requires populated `peptide_qvalue` or
`pg_global_qvalue` input. Missing rate uses the complete distinct
`(protein, peptide)` universe among the surviving technical runs in each sample.
Named-score filtering is applied before normalization and aggregation. A score
in `additional_scores` matches `score_name` exactly, and the filter fails if the
requested score is missing or has inconsistent `higher_better` values. A file
without
`additional_scores`, or whose fixed layout lacks the score, reads `qvalue`,
`pg_qvalue` and `parent_ion_fraction` from the `precursor_qvalue`,
`pg_global_qvalue` and `parent_ion_fraction` columns; the q-values pass at or
below the threshold and `parent_ion_fraction` at or above it.
Rows without the requested score still fail the filter. An INFO message
reports their count and the transferred count. `match_qvalue` is not used as a
substitute for the requested score.
Active unsupported filter-config values are rejected instead of being logged and
ignored.

---

## features2sites

Site-level log2 ratios for TMT data: each localized modification site gets a
ratio to its plex reference in every sample. Features come from a QPX feature
parquet; sites come from QPX PSM files whose `modification_candidates` carry the
localization of each PSM (for example the output of onsite). A PSM belongs to
the feature of its `feature_id`, or, without one, to the feature whose `psm_ids`
list its `psm_id`, so the PSM files and the feature parquet must come from the
same dataset. Each peptide is placed on the PSM row's non-null
`anchor_protein` if present, or on the linked feature's `anchor_protein`
otherwise. The QPX PSM view does not define `anchor_protein`. The protein is
looked up in the FASTA by the first token of its header
(`sp|P08237|PFKAM_HUMAN`) or by its accession (`P08237`, the form QPX writes).

```bash
mokume quantify features2sites \
  --parquet features.parquet \
  --localization runs/ \
  --sdrf samples.sdrf.tsv \
  --fasta proteins.fasta \
  --modification UNIMOD:21 \
  --irs-reference-sample Pool1 --irs-reference-sample Pool2 \
  -o phospho_sites.tsv
```

A precursor's log2 ratio is its channel over the reference channel of its plex.
`--ratio-normalization median` (the default) subtracts the sample's median
precursor ratio in each plex first, over the precursors of all sites, so a
precursor of several sites counts once for each. A precursor measured in
several plexes, as in a label swap, then takes the median of its plex ratios.
A site's ratio in a sample is the median of the ratios of its precursors
(peptidoform and charge); a feature that carries several sites counts for each
of them. A PSM is kept when each requested modification on it passes:

- With LucXor scores (onsite `--score lucxor`), its local false localization rate is at most
  `--max-local-flr`, and its sites are the best candidates by LucXor site score.
- Without them, its sites are its most probable candidates by the candidate
  `probability` (for example onsite `--score phosphors` or andes IPF), each at
  least `--min-site-probability` (default 0.75, class I sites). It fails when an
  assigned candidate has no probability, a site the producer did not localize.
  Without any probability, only a single possible placement passes.

A requested modification that a PSM lists in `modifications` but no candidate
covers, as in quantms output without onsite or in andes output for a single
possible placement, passes only when its listed positions are all the positions
on the peptide that the SDRF `comment[modification parameters]` of that
modification allow (`TA` residues at `PP`) in the SDRF rows of the PSM's data
file (`run_file_name` against `comment[data file]`). `Any N-term` and
`Any C-term` allow the peptide termini; `Protein N-term` allows the N-terminus
only of a peptide that starts its anchor protein, at the first residue or at
the second after the initiator methionine, and `Protein C-term` only of a
peptide that ends it. When the peptide occurs more than once in the anchor
protein and the occurrences allow different positions, the modification is
not placed. It fails otherwise, when the SDRF does not list the modification,
and when the PSM's run is not a data file of the SDRF (counted separately).

A peptide found more than once in its protein is placed at its first
occurrence.

Terminal candidates (position 0, the peptide N-terminus, or past the last
residue, the C-terminus) are not residue sites: they count for the localization
cut of their PSM but give no row in the output and do not raise the multiplicity
of residue sites on the same peptide. A protein N-terminal acetyl is therefore
not reported. A kept PSM linked to no feature, or without an anchor protein
(its feature has none or is not in the parquet, for example after the protein
FDR), is skipped and counted. The same localization file named twice (directly
and through its directory) is read once.

One call quantifies one enrichment. `--modification` may be repeated for
modifications that occur in the same localization files, but modifications of
different enrichments (for example acetyl and ubiquitin remnant runs) are
quantified in separate calls, each with its own localization files and output.
Multiplicity counts the sites of the modification on the same peptide, up to 3.

| Option | Default | Description |
|--------|---------|-------------|
| `-p`, `--parquet` | required | Feature-level QPX parquet with `feature_id`, `anchor_protein` and reporter intensities, and `psm_ids` for PSM files without `feature_id` |
| `--localization` | required | QPX PSM parquet with `modification_candidates`, or a directory of `*.psm.parquet` files (sorted; an error if it has none); repeatable |
| `-s`, `--sdrf` | required | SDRF with the reporter label and plex of each sample, and the modification parameters |
| `--fasta` | required | Protein sequences used to place peptide sites on protein positions |
| `--modification` | required | UNIMOD accession to quantify, for example `UNIMOD:21` (phospho), `UNIMOD:1` (acetyl), `UNIMOD:121` (GG remnant); repeatable |
| `--max-local-flr` | `0.01` | Largest local false localization rate of a kept PSM, for modifications with LucXor scores |
| `--min-site-probability` | `0.75` | Smallest `probability` of each placed site, for modifications without LucXor scores |
| `--irs-reference-sample`, `--irs-sdrf-column` with `--irs-sdrf-value`, `--irs-reference-regex` | pooled samples | Reference samples, as for `--quant-method ratio` |
| `--irs-plex-column` | auto | SDRF column naming each channel's plex |
| `--irs-missing-reference` | fail | Only `drop` is accepted. It warns and leaves out plexes without a measured reference. The run still fails when samples have data but no plex has both a sample and a reference sample with data. |
| `--ratio-fraction-merge` | `mean` | Fraction merge strategy: mean or max |
| `--ratio-normalization` | `median` | `median` centres each sample's precursor ratios in each plex, `none` keeps the raw ratios; unlike `features2proteins`, the default is `median` |
| `-o`, `--output` | required | Long table; parquet when the name ends in `.parquet`, TSV otherwise |

The output has one row per site and sample, with the columns `site_id`,
`protein`, `residue`, `position`, `modification`, `multiplicity`, `sample`,
`log2_ratio`, `n_features`, where
`site_id = <protein>_<residue><position>_<modification>_<multiplicity>`.
`n_features` is the number of precursors behind the ratio. In parquet output,
`position`, `multiplicity` and `n_features` are int64. The command prints
how many features joined to a localized site, how many sites were quantified,
how many PSMs were dropped for decoy status, localization, a protein missing from
the FASTA, no linked feature or no anchor protein, and how many features had PSMs that placed a modification
on different residues (such a feature feeds each of those sites).

---

## peptides2protein

Protein quantification from normalized peptide data.

```bash
mokume quantify peptides2protein [OPTIONS]
```

| Option | Default | Description |
|--------|---------|-------------|
| `-p/--peptides` | required | Input peptide intensity file |
| `-f/--fasta` | none | FASTA file (required for piBAQ) |
| `--quant-method` | `pibaq` | Method: pibaq, `top<N>` (top3, top5, top10, ...), maxlfq, sum, directlfq |
| `--maxlfq-min-ratio-count` | `2` | Minimum shared peptide species per sample pair (MaxLFQ only) |
| `--stabilize` | off | Enable overlap-dependent large-ratio stabilization (MaxLFQ only; may worsen some ratios) |
| `--weight-column` | none | Column of per-row weights in (0, 1]: MaxLFQ takes weighted pair medians and `top<N>` takes the highest-weight rows first (MaxLFQ and `top<N>` only) |
| `--enzyme` | `Trypsin` | Enzyme for in-silico digestion |
| `--normalize` | off | Normalize quantification values |
| `--min-aa` | 7 | Min amino acid length |
| `--max-aa` | 30 | Max amino acid length |
| `--tpa` | off | Calculate TPA (piBAQ only) |
| `--ruler` | off | ProteomicRuler (piBAQ only) |
| `--ploidy` | 2 with `--ruler` | Positive ploidy number (ruler only) |
| `--organism` | `human` with `--ruler` | Organism for histone data (ruler only) |
| `--cpc` | 200 with `--ruler` | Positive cellular protein concentration in g/L (ruler only) |
| `-t/--threads` | auto | Positive worker count for MaxLFQ and DirectLFQ |
| `--directlfq-min-nonan` | 1 | Min non-NaN for DirectLFQ |
| `--families` | none | YAML file with explicit family overrides (piBAQ only; see [user guide](../user-guide/peptides2protein.md#family-discovery-tuning)) |
| `--min-shared` | 2 | Minimum shared peptides for auto-family discovery (piBAQ only) |
| `--min-anchors` | 1 | Anchor threshold; if no member reaches it, shared signal is split equally and evidence is `family_only` (piBAQ only) |
| `--high-anchor-threshold` | 3 | Anchors every member must reach for `EvidenceLevel=high` (piBAQ only) |
| `-o/--output` | required | Output file path |
| `--qc-report` | none | Generate the piBAQ QC PDF at this path after native quantification |

Use `--quant-method top5` or `--quant-method top10` for Top5 or Top10-style quantification; `top3` is the named method from [Silva et al. 2006](https://doi.org/10.1074/mcp.M500230-MCP200). `--output` is required for every method.

!!! note "piBAQ uses the installed pyOpenMS catalog"
    Both piBAQ commands query the installed pyOpenMS `ProteaseDB` at runtime and
    support its complete catalog. Python digests the FASTA and passes the full
    protein-to-theoretical-peptide map into Rust. At `debug` or `info` log level,
    the run log records the pyOpenMS version, canonical enzyme, catalog SHA-256,
    peptide-length bounds, and missed-cleavage count.

!!! note "`--qc-report` plots the native result table"
    Rust writes the piBAQ table first, then the wheel renders the density and box
    plots from those exact values. Install `mokume[analysis]` to use this option.

---

## correct-batches

Standalone batch correction for pre-quantified data.

```bash
mokume correct-batches [OPTIONS]
```

| Option | Default | Description |
|--------|---------|-------------|
| `-i/--input` | required | Directory with TSV files |
| `-p/--pattern` | `*pibaq.tsv` | File matching pattern |
| `-o/--output` | required | Output file path |
| `--sample-id-column` | `SampleID` | Sample ID column |
| `--protein-id-column` | `ProteinName` | Protein ID column |
| `--pibaq-raw-column` | `PiBAQ` | Raw intensity column |
| `--pibaq-corrected-column` | `PiBAQBec` | Corrected intensity column |
| `--comment` | `#` | Comment character |
| `--sep` | `\t` | Field separator |
| `--export-anndata` | off | Export to AnnData h5ad |

ComBat here is the native Rust implementation, checked against Bioconductor sva 3.58.0.
The combined protein × sample matrix must be complete and finite; structural
gaps, blanks, `NaN`, and infinities fail instead of being silently filled with
zero. Explicit numeric zero remains a valid observation. The `.h5ad` written by
`--export-anndata` is Rust-native and verified to round-trip through
`anndata.read_h5ad`. This command does not expose batch-method or covariate
options; for those, use `features2proteins --batch-correction`.

---

## Periphery commands

These commands ship in the `pip install mokume` wheel but remain implemented in
Python rather than the Rust compute kernel:

```bash
pip install "mokume[analysis]"
mokume plot tsne --input ./proteins --pattern proteins.tsv --output tsne.pdf

pip install "mokume[tissuemap]"
mokume tissuemap --input ./data --outdir ./out --threads 24
```

t-SNE visualization reads protein tables, while TissueMap derives a downstream
atlas from QPX data. See the [Python API](python-api.md) for the corresponding
in-process functions and the full periphery surface.
