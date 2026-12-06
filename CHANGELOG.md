# Changelog

## 0.2.0 (unreleased)

The Rust-backed `mokume` wheel replaces the pure-Python 0.1.0 release as the
default distribution. The pure-Python implementation continues as `mokume-py`.

### Changed

- `--tmt-impurity` rejects inputs whose matching QPX provenance declares
  `isotope_corrected=true`, preventing a second isotope-impurity correction.
- Spectral counts retain rank-one PSMs when rank is supplied and count each
  `(run_file_name, scan, sequence)` once. Different peptides in a chimeric
  spectrum count separately; conflicting protein or sample assignments fail.
- `--filter-score` logs how many feature rows are discarded for lacking the
  requested score, including transferred rows when their origin is available.
  A null field of a struct `additional_scores` counts as lacking the score,
  as the QPX fixed struct layout writes it, instead of failing the run.
- `--quant-method maxlfq` and `MaxLFQQuantification` run the MaxLFQ solver
  (Cox et al., 2014, Eq. 3): a least-squares fit to the median log ratios of the
  peptide species that each sample pair shares. In 0.1.0 they ran DirectLFQ when
  it was installed and otherwise a DirectLFQ-style trace alignment with median
  aggregation, so results differ between 0.1.0 and 0.2.0 under the same name.
- `features2proteins` defaults the sample normalization of MaxLFQ, `top<N>`,
  `sum` and `median` to `hierarchical`, in the Rust CLI and in mokume-py. The
  Rust CLI keeps `global-median` when `--normalization-proteins` is given. The
  global median follows each run's detection depth and match-between-runs
  transfers; pass `--sample-normalization global-median` to keep it. With the
  new default, `sum` reports a protein that has no peptide in a sample as
  missing instead of 0.
- mokume-py's `NormalizationConfig` leaves both methods unset by default, and
  `PipelineConfig` fills them with the same defaults per quantification method,
  so DirectLFQ, ratio and `peptide_count` no longer need an explicit `none`.
- mokume-py's MaxLFQ marks samples without a supported pair ratio as missing
  (NaN) instead of zero. Protein tables already left these samples out.
- `ratio` applies `--min-unique` per (protein, sample) and counts the peptides
  with a positive intensity in the sample and in its plex reference, in the Rust
  kernel and in mokume-py; it counted every peptide of the protein before. The
  Rust DEqMS peptide counts of `ratio` count the same peptides.
- mokume-py uses the `ratio` and `abd` protein values as the log2 values they
  are: differential expression, imputation, the coverage and sample-correlation
  filters, the PCA and heatmap plots, the interactive report and the AnnData
  `_log2` layer no longer take their log2 again, and zero and negative values
  count as measurements. `abd` IRS computes its factors on 2^value and shifts
  the log2 values by them, and `ratio` rejects imputation. mokume-py's `ratio`
  averages fractions over positive intensities only, and `run_pipeline` now
  runs `ratio` and the `abd` aliases, which it failed to construct before.
- `mokume plot de`, `mokume plot pca` and `mokume interactive-report` take
  `--log2` for a protein matrix that already holds log2 values, as `ratio` and
  `abd` write it; they took the log2 of such a matrix again.
- `--filter-score` reads the typed `peptide_qvalue`, `precursor_qvalue` and
  `global_qvalue` columns whenever the file has them, also when some rows are
  null; a null value fails the filter. QPX files without these columns still use
  `additional_scores`. mokume-py keeps rows with a null `is_decoy` as targets,
  like the Rust kernel.
- Protein groups are identified by their member set, so the same accessions in
  another stored order form one group, named by the smallest observed order.
  mokume-py's low-frequency peptide filter, DEqMS peptide counts, ratio
  quantification and TissueMap use the group instead of `anchor_protein`;
  TissueMap keeps `anchor_protein` as an annotation column.
- The Rust `features2proteins` uses the `ratio` and `abd` values as the log2
  values they are in differential expression and imputation, instead of taking
  their log2 again, and keeps zero and negative values as measurements, also in
  the coverage filter. `abd` IRS computes its factors on 2^value and shifts
  the log2 values by them. `ratio` rejects imputation.
- The Rust `ratio` fails when a plex has measured samples but no measured
  reference sample, and names the plex and its samples; those samples were
  dropped from the matrix without a message before. `--irs-missing-reference
  drop` leaves them out with a warning instead. It also fails when every
  measured sample is a reference sample, where it wrote an empty matrix before,
  and names what selected the references. SDRF rows without data are
  not checked. A reference sample that is not a `source name` in the SDRF is an
  error; before, a misspelled name dropped samples without a message. A
  measured sample without a plex (an empty `--irs-plex-column` cell) is an
  error instead of being divided by a reference guessed from its name.
- `--irs-sdrf-value` matches an ontology cell such as
  `NT=SILAC light;AC=PRIDE:0000326` on its `NT=` name, for IRS and `ratio`.
  When no requested value matches a row, the error lists the column's values.

### Added

- `features2proteins --quant-method ratio` accepts `--irs-sdrf-column` with
  `--irs-sdrf-value` to choose the reference channel, so a SILAC run can use
  `comment[label]` = `SILAC light`, or a condition column for label-swapped
  runs, and `--irs-plex-column` to set the plexes (Rust kernel only).
- `features2proteins --ratio-normalization median` subtracts from each
  sample's peptide log2 ratios their median before the protein median, which
  removes the mixing error of a SILAC run; the default `none` keeps the
  previous output (Rust kernel only).

- `features2proteins --quant-method vref-median`: centres each PSM's reporter
  log2 intensities on their mean and takes the per-channel median over the
  protein's PSMs, with the protein's median PSM level added back, so one bright
  PSM no longer decides the protein profile as it does with `sum`.
- `features2proteins --protein-median-center` scales each sample so its median
  over proteins equals the median of all sample medians, after aggregation
  and IRS. The count methods reject it.

- `features2proteins --transferred-weight` and `peptides2protein
  --weight-column` weigh measurements in MaxLFQ pair medians and in `top<N>`
  selection (Rust kernel only).
- `features2proteins --run` and `features2peptides --run` take the samples
  from a QPX run view (`run.samples`, matched by exact run and label) instead
  of an SDRF; each sample is its own condition.

### Removed

- Unused 0.1.0 helpers: `get_log_file_path`, `handle_nonstandard_aa`,
  `SummarizationMethod.pandas_agg_func` and the `GLOBALMEDIAN` and
  `CONDITIONMEDIAN` constants.
- Unused 0.1.0 code in mokume-py: the `mokume.summarization` module,
  `FilterAction`, `FilterPipeline.add_filter`, `Feature.csv2parquet`,
  `Feature.iter_conditions`, `Feature.get_report_condition_from_database`,
  `total_intensity_normalize`, `get_available_methods` and the
  `Combiner.samples_number` and `Combiner.batch_index` attributes.
