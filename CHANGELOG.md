# Changelog

## 0.2.0 (2027-01-02)

The Rust-backed `mokume` wheel replaces the pure-Python 0.1.0 release. The
Rust kernel computes the steps of the 0.1.0 Python computation API, which is
removed (see Removed).

### Changed

- `features2proteins`, `features2peptides` and `features2sites` skip the
  reporter channels that the SDRF does not list for a run, and warn about each.
  They stopped with an error before, so an SDRF without the empty channels of a
  plex could not be used. They still stop when the SDRF lists a channel of the
  run that no feature has, since the two may be one channel under two names.
- Sample-level peptide exports and quantification methods that merge runs by
  maximum take the maximum ion intensity within each technical replicate.
  They average those maxima across the replicates that measured the ion.
- QPX marks `unique` true only for a peptide of a one-protein group, in feature
  files of specification 1.3 or later, in all CDAP, Spectronaut and quantms
  MSstats conversions, in MaxQuant conversions by QPX 1.3.0 and in OpenMS
  consensusXML conversions from QPX 1.1.4, and some converters only when the
  peptide maps to no other protein. A file that QPX rewrote follows the
  definition that its footer names in `qpx.unique_definition`. So
  `features2proteins` and `features2peptides`, when they quantify from unique
  peptides, dropped every multi-protein group of these files and the peptides
  of one-protein groups that also map to a protein in no group. A
  `unique = false` peptide now counts as unique to its group when the pepmap
  view beside the feature file maps it to its group and to no protein of another
  group, a protein of its group included when another group lists it too, or, in
  a multi-protein group of a converter that writes no pepmap (OpenMS
  consensusXML, Spectronaut, CDAP and quantms MSstats), when its group shares no
  protein with another group of the file. From QPX specification 1.5 the
  feature's `is_group_unique` decides instead wherever it is set, so a
  conversion without a pepmap keeps the peptides unique to its groups. A row
  without a group, which the reader assigns to its anchor protein, counts as
  shared unless the file lists that protein as a group of its own or lists no
  group at all. Other MaxQuant, DIA-NN, FragPipe and Proteome Discoverer files
  without a pepmap keep `unique` as written. More groups are reported: 900
  instead of 820 on PXD001819 MaxQuant, 836 instead of 762 on PXD036609 DIA-NN
  and 351 instead of 323 on PXD081924 FragPipe converted with QPX 1.4.0, 838
  instead of 824 on the quantms PXD070151 consensusXML converted with QPX 1.1.4,
  463 instead of 291 on the CDAP reports of PDC000251 converted before QPX 1.1,
  and 7,813 instead of 7,772 on an andes search of the CPTAC SKCM
  phosphoproteome (PDC000734) converted to specification 1.5. With run and
  sample normalization off only the groups whose peptides change move. With the
  defaults the other groups move too, because the added peptides enter
  normalization: by a median 0.06 to 0.9% (at most 2.5%) on the MaxQuant,
  consensusXML and quantms MSstats files measured; on PXD036609, whose
  one-protein groups gain 17,124 feature rows, and on PXD081924 each sample
  moves as a whole, which shifts the ratios between samples by up to 7.7% and
  6.0%. On PXD001819 MaxQuant and PXD036609 DIA-NN a specification 1.5 file
  gives the same result as the QPX 1.4.0 file with its pepmap. The
  `<prefix>-1.feature.parquet`, `<prefix>-2.feature.parquet`, ... parts that
  `qpxc merge` writes for sources with different identity composites read the
  merged `<prefix>.pepmap.parquet`: the PXD081924 FragPipe part of a merge with
  a Proteome Discoverer dataset, both converted with QPX 1.4.0, gives the same
  result as the dataset read alone. Other files and `--msstats` input are
  unchanged.
- `features2proteins --quant-method vref-median` weighs each PSM by the
  measures of its isolation window: the precursor purity, read from the QPX
  feature column `parent_ion_fraction`, and the share of the reporter signal
  from co-isolated peptides, read from the QPX score `reporter_interference`
  (`precursor_purity` and `interference` in a file of andes). How much each
  measure tells is learned from the input: from how far the PSMs of a protein
  deviate from its other PSMs towards the mean profile of the plex. No PSM is
  left out. On six TMTpro acquisitions
  of the two-proteome mixture PXD021661 (MS2 and MS3, with and without FAIMS),
  compared with the unweighted median of the PSMs with a purity of at least 0.7,
  it quantifies 5 to 9% more proteins at 1% protein FDR and finds more of the
  changed ones; the ratio error changes by -12 to +5%. Other methods, and inputs
  without these measures, are unchanged.
- `features2proteins --quant-method vref-median` aligns each PSM to its protein by
  the median distance to the protein's values in the channels that other PSMs
  observe too, no longer only by the mean of the channels it observes, which
  missing and nearly empty channels shifted. On the
  two-proteome plasma mixtures PXD036799 (TMTpro, channels with 1 to 32 parts of
  yeast) the ratio error is 1.8% lower (95% interval 1.1 to 2.3%) and more of the
  changed ratios are found; on PXD027248, whose channels all hold yeast, neither
  changes.
- `features2proteins --quant-method vref-median` also weighs a PSM by
  `explained_ion_current`, how much of its MS2 signal the peptide explains, as a
  rank within the run. It sees co-isolated peptides that the
  survey scan does not show, which matters most for MS3 reporters, where the
  purity was the only measure. On the six acquisitions of PXD021661 the ratio
  error is 0 to 22% lower, most with SPS-MS3, and no fewer changed proteins are
  found; on PXD036799 nothing changes. Files that lack the measure are unchanged.
- The weighted median of `features2proteins --quant-method vref-median` is
  interpolated by how many PSMs its weights effectively hold: up to two the heavier
  PSM still gives the value, from three on the weighted Hyndman–Fan type 7 median
  spreads it over the PSMs around the middle of the weight, and in between the two
  are blended. A PSM of almost no weight does not decide between two heavier ones,
  and the PSMs are aligned as before. With andes measures on three runs of
  PXD020815 (TMTpro, yeast at five levels in a human background) 4.6% more changed
  yeast proteins are found ahead of the first 1% of human ones (95% interval 2.8 to
  6.2%) at the same ratio error (+0.1%, -0.2 to +0.4%); on PXD007683 (SPS-MS3)
  0.3% more (0.1 to 0.7%), the ratio error +0.7% (-0.3 to +2.1%). With equal
  weights the values change only by rounding, and the MaxLFQ methods are unchanged.
- `features2proteins --quant-method vref-median` takes the profile of a protein in
  two parts: its shape from all PSMs and its size from the clean ones, one size for
  all plexes of the protein. Co-isolated peptides shrink the profile of a PSM and
  mostly keep its shape, so of two PSMs the lighter one now adds to the shape and no
  longer counts for nothing, and a large change is still not averaged down. On 16
  known-ratio sets of nine public datasets, all used during development, 1.2% more
  changed proteins are found (95% interval 1.0 to 1.5%) at a 1.4% lower ratio error
  (1.0 to 1.8%), and none of the sets gets worse. On sets not used for development
  the gain is smaller: 0.3% more on PXD013277 (0.1 to 0.5%) at the same ratio error,
  and two runs of PXD012285 did not decide (+0.7%, -0.7 to 2.4%). Files without scan
  measures, where all PSMs weigh the same, are unchanged.
- limma and DEqMS add the error that co-isolated peptides cause in all replicates
  to the standard error of every log2 fold change, when `features2proteins
  --quant-method vref-median` has the scan measures it weighs the PSMs by. What
  of the added signal differs between two groups is the same in their replicates,
  so their variance does not show it. On eight sets of two-proteome mixtures
  (PXD007683, PXD020815 with MS2 and with MS3 reporters, PXD021661, PXD027248,
  PXD040449, PXD043660 and PXD062540) the unchanged proteins, or changed ones with
  the wrong sign, among those that DEqMS reports at an adjusted p-value of 0.05
  fall from 15% to 6% on average, and on every set. 1.9% more changed proteins are
  found at the same number of unchanged ones, and the list holds 2.7% fewer of them.
  In a tumour study (PDC000735, metastasis against primary in eight plexes) DEqMS
  reports 14% fewer proteins, 3% fewer among those with a log2 fold change of at
  least 0.5; random halves of the samples get no added error in five of ten draws and
  at most four fifths of that of the real contrast in the others. LimROTS,
  ROTS, proDA and designs with `--de-covariate` or `--de-block` do not include the
  error and warn about it. Other quantification methods, and inputs without these
  measures, are unchanged.
- `features2proteins --quant-method vref-median` centres its samples by the ratios
  of the proteins by default (`--protein-median-center`) and no longer scales the
  reporter intensities to a common median (`--sample-normalization
  global-median`, which stays available, as does `none`). The median intensity
  moves with every changed protein that crosses it and with every weak protein
  that a sample misses, which shifts the proteins that do not change. On nine
  runs of two-proteome mixtures (PXD007683, PXD013277, PXD020815 with MS2 and
  with MS3 reporters, PXD021661, PXD027248, PXD040449, PXD043660 and PXD062540)
  the median log2 ratio of the unchanged proteins is off by 0.02 instead of 0.16
  on average. Of the proteins that DEqMS reports at an adjusted p-value of 0.05,
  5% instead of 21% are unchanged or have the wrong sign, and 12% more changed
  proteins are reported. In 16 CPTAC proteomes the
  spread of a protein within a plex is lower in every one (0.9 to 10.4%), and the
  members of protein complexes vary together more clearly in 14, less clearly in
  none. Where more than half of the proteins change in one direction no centring
  on all proteins is right; name constant ones with `--normalization-proteins`.
- The unique-peptide filter (`--min-unique` in `features2proteins` and
  `features2peptides`, `min_unique_peptides` in filter configs and the Python
  API) defaults to 0, no filtering; it was 2. Proteins with one peptide in a
  sample are now reported unless the filter is requested. Pass `--min-unique 2`
  (or `min_unique_peptides: 2`) for the previous behaviour.
- `--tmt-impurity` rejects inputs whose matching QPX provenance declares
  `isotope_corrected=true`, preventing a second isotope-impurity correction.
- A reporter channel at or below 1e-6 of the largest channel of its QPX row
  counts as empty. The isotope correction of OpenMS leaves about 1e-16 of the row
  in a channel without signal, which was read as a measured intensity: on the
  CPTAC SKCM phosphoproteome (PDC000734) 310 of 3,986,869 channels gave `ratio`
  values up to log2 55 and DirectLFQ values down to log2 -45. TissueMap leaves
  these channels out as well, with and without a reference channel, and a NaN or
  infinite intensity too. `--tmt-impurity` already cleared its own residue at
  this fraction. MS1 labels such as SILAC are read as they are.
- Spectral counts retain rank-one PSMs when rank is supplied and count each
  `(run_file_name, scan, sequence)` once. Different peptides in a chimeric
  spectrum count separately; conflicting protein or sample assignments fail.
- `--filter-score` logs how many feature rows are discarded for lacking the
  requested score, including transferred rows when their origin is available.
  A null field of a struct `additional_scores` counts as lacking the score,
  as the QPX fixed struct layout writes it, instead of failing the run. The
  run fails when no row has a value of the requested score, or when no row
  with a value has a measured intensity; rows that all fall below the cutoff
  still give an empty result.
- `--quant-method maxlfq` runs the MaxLFQ solver (Cox et al., 2014, Eq. 3): a
  least-squares fit to the median log ratios of the peptide species that each
  sample pair shares. In 0.1.0 `maxlfq` ran DirectLFQ when it was installed and
  otherwise a DirectLFQ-style trace alignment with median aggregation, so results
  differ between 0.1.0 and 0.2.0 under the same name. Each solved group of
  samples keeps the summed input intensity of its own samples: intensity seen
  only in a sample left without a valid ratio does not enter a protein's scale,
  as in MaxQuant output.
- `features2proteins` defaults the sample normalization of MaxLFQ, `top<N>`,
  `sum` and `median` to `hierarchical`. It keeps `global-median` when
  `--normalization-proteins` is given. The
  global median follows each run's detection depth and match-between-runs
  transfers; pass `--sample-normalization global-median` to keep it. With the
  new default, `sum` reports a protein that has no peptide in a sample as
  missing instead of 0.
- `ratio` applies `--min-unique` per (protein, sample) and counts the peptides
  with a positive intensity in the sample and in its plex reference; it counted
  every peptide of the protein before. The DEqMS peptide counts of `ratio`
  count the same peptides.
- `mokume plot de`, `mokume plot pca`, `mokume plot profile` and
  `mokume interactive-report` take `--log2` for a protein matrix that already holds log2 values, as `ratio` and
  `abd` write it; they took the log2 of such a matrix again.
- `mokume tissuemap` exits with status 1 instead of 0 when it finds no dataset
  or a dataset fails, and logs which datasets failed. It still processes the
  remaining datasets; a dataset skipped for too few samples or proteins does not
  count as failed. `mokume.tissuemap(...)` raises `RuntimeError` in these cases.
- `mokume.tissuemap(...)` can be called again in the same process. The first call
  imported the `mokume.tissuemap` package, which replaced the function, so a
  second call such as a run after `generate_config` failed with `TypeError`.
- Differential expression labels each condition by the short form of its
  factor value, such as `12500 amol` for `CT=mixture;QY=12500 amol;CN=UPS1`,
  only when no other condition shortens to the same label; such conditions keep
  their full values and stay apart, where they were merged before. A contrast
  may name a condition by its full value or its label, and a short name that
  fits several conditions fails with their full values. Result file names
  replace `/` and `\` in condition names with `_`.
- limma results report limma's B statistic, the log odds of differential
  expression from `eBayes`; the column held 0.
- When DEqMS cannot fit its peptide-count trend, because fewer than four
  proteins have a usable count and variance, the counts do not vary or the
  trend is not finite, it reports limma's `eBayes` statistics for the contrast
  as before and now logs why. In an ensemble such a member votes as `limma`,
  once beside a `limma` member, and the log warns when fewer distinct methods
  than `--de-ensemble-min-k` remain.
- A `rots` member of an ensemble enters the Cauchy combination with at least one
  over the number of pooled permuted statistics, the floor LimROTS uses, where
  its permutation p-value is 0. The 0 was taken as about 1e-308, so such a
  protein got a combined p-value near that whatever the other members reported.
  `rots` on its own still reports 0, and ensembles without a `rots` member, such
  as the default one, are unchanged.
- `--filter-score` reads the typed `peptide_qvalue`, `precursor_qvalue` and
  `global_qvalue` columns whenever the file has them, also when some rows are
  null; a null value fails the filter. QPX files without these columns still use
  `additional_scores`.
- `--filter-score qvalue`, `pg_qvalue` and `parent_ion_fraction` read the
  `precursor_qvalue`, `pg_global_qvalue` and `parent_ion_fraction` columns in
  a file whose `additional_scores` holds no such score: a fixed layout that
  does not list it, as QPX 1.4 writes Spectronaut and Proteome Discoverer
  features, or no `additional_scores` column. Such files failed for lacking
  the score. `parent_ion_fraction` is higher-is-better. A file with the score,
  such as DIA-NN's run-level `pg_qvalue`, reads only its own values, so a row
  without one has no score.
- Protein groups are identified by their member set, so the same accessions in
  another stored order form one group, named by the smallest observed order.
  TissueMap uses the group instead of `anchor_protein` and keeps
  `anchor_protein` as an annotation column.
- TissueMap builds the value of a TMT sample with a reference (GIS) channel
  from per-feature ratios: each feature's sample intensity is divided by the
  mean of the same feature's reference channels, and the median log ratio over
  a peptide's features, then over a protein's peptides, gives the protein
  value as a ratio to the reference. It summed the ratios over all features
  of the protein before, so a sample whose plex detected more peptides of a
  protein got a larger value.
- TissueMap takes the reference channels of a TMT dataset from the QPX
  metadata alone: a run's `channel_role`, the sample types `reference` and
  `bridge`, a source name with the word reference or bridge and an organism
  part that names a reference, pool or bridge. A sample that `pooled_sample`
  describes as a pool is a reference in a run that also measures other
  samples; it was one in any run before, so a dataset of pooled study samples
  had no sample left. When the metadata named no reference, TissueMap took the
  TMT126 and TMT131 channels before, which in most such datasets are study
  samples; it sums the reporter intensities of such a dataset now. Channels
  declared carrier or empty, and channels not declared a reference whose
  sample type is carrier or empty, enter neither the ratios nor the sums. When
  only some runs have a reference, a warning counts the samples measured only
  in the runs left out and names up to five; these runs were dropped without
  notice before.
- `features2proteins` uses the `ratio` and `abd` values as the log2 values they
  are in differential expression and imputation, instead of taking their log2
  again, and keeps zero and negative values as measurements, also in the
  coverage filter. `abd` IRS computes its factors on 2^value and shifts the
  log2 values by them. `ratio` rejects imputation.
- `ratio` fails when a plex has measured samples but no measured reference
  sample, and names the plex and its samples; those samples were dropped from
  the matrix without a message before. `--irs-missing-reference drop` leaves
  them out with a warning. The run still fails when samples have data but no
  plex has both a sample and a reference sample with data. It also fails when
  every measured sample is a reference sample, where it wrote an empty matrix
  before, and names what selected the references. SDRF rows without data are not
  checked. A reference sample that is not a `source name` in the SDRF is an
  error; before, a misspelled name dropped samples without a message. A measured
  channel whose SDRF row has no `--irs-plex-column` value is an error instead of
  being divided by a reference guessed from its name.
- `ratio` assigns a plex to each channel (data file and label):
  data files with the same channels form a plex, so a fraction whose SDRF rows
  list other channels forms its own, and `--irs-plex-column` is read for each
  SDRF row. A sample measured in several plexes, such as a label
  swap that keeps its names, takes for each peptide the median of its ratios in
  those plexes instead of one ratio of its intensities averaged over them, and
  `--ratio-normalization median` centres each plex separately. A reference
  name shared by several experiments, such as a super-SILAC mix, serves each of
  them; it formed a plex of its own before. `--irs-sdrf-value` makes a sample a
  reference only in the plexes of its matching rows, and `--tmt-row-merge
  best-row` and `--tmt-interference-floor` use the same plexes, grouping the
  data files whose channels are in the same set of plexes.
- `ratio` divides each peptidoform and charge by its own reference intensity in
  the plex, and a peptide's ratio in a plex is the median over them. It averaged
  all peptidoforms of a sequence at one charge before dividing, so a sample with
  only the oxidized peptide was divided by a reference with only the unmodified
  one. A peptide without a form measured in both channels now has no ratio, and
  its peptidoforms still count once for `--min-unique`. With the default
  `--ratio-normalization none`, only proteins with a peptide in several
  peptidoforms change: 3 to 12% of the matrix cells of six TMT and one SILAC
  dataset, by a median 0.01 to 0.02 log2, and 27% of those of the CPTAC SKCM
  phosphoproteome (PDC000734), by a median 0.06. `median` centres each channel
  on all its peptides, so it can shift the other proteins as well.
- `ratio` names each protein by its whole group, as the other methods do. It
  named a unique row by its first accession, so the unique rows of a group such
  as `A;B` counted for `A`, together with those of a group `A`, and with
  `--shared-peptides razor` the shared rows of `A;B` formed a protein of their
  own.
- SDRF label cells such as `AC=MS:1002623;nt=TMT127N` match their channel by
  the `NT=` name with the marker in any case, as `--irs-sdrf-value` does; a
  lower-case `nt=` label did not match its channel before.
- `--irs-sdrf-value` with a plain name such as `SILAC light` matches an
  ontology cell such as `NT=SILAC light;AC=PRIDE:0000326` on its `NT=` name,
  for IRS and `ratio`; a value with `key=value` parts matches the cells that
  have all of them, in any order.
  When no requested value matches a row, the error lists the column's values.
- TissueMap batch correction runs the kernel's ComBat instead of pyCombat on a
  matrix whose missing cells were filled with the protein median. Each
  protein's batch effects are estimated from its observed cells, as sva 3.58.0
  does for missing values, so a protein absent from a whole batch is corrected
  in the batches that observe it; corrected values differ from pyCombat. A
  protein whose priors are undefined keeps its measured values.
- TissueMap fills the PCA input cells that imputation leaves missing, such as
  those of a sample with no observed value among the embedding proteins, with
  the protein mean, and `mokume tissuemap --impute-method` accepts every kernel
  imputation method. When the kernel cannot run the method on a dataset, as
  `impseq` and `seqknn` cannot without complete proteins, every missing cell
  takes the protein mean instead of the sample median; other kernel errors
  fail. The embedding and marker AnnData record the requested and applied
  methods and how many cells each filled (`uns["embedding_metrics"]
  ["imputation"]`, `uns["marker_imputation"]`).
- The `plugin` extra requires `mcp` 2.3 or a later 2.x release, and the plugin
  MCP server runs on the `mcp` 2 API.
- The `quantify` commands and `correct-batches` write each output file beside
  its target and move it into place once it is complete, so a failed run
  leaves an earlier output intact. Before reading the feature data, the
  `quantify` commands refuse an output path that names an input file or
  another output, through hard and symbolic links too, and two contrasts whose
  result files would share a name.
- Normalization references, the Ratio reference mean, Run-QC run totals and
  the sample correlation filter add their terms in a fixed order, so repeated
  runs on the same input give identical output.
- The peptide Parquet export stores `SampleID` and `Condition` with 32-bit
  dictionary indices; it failed with more than 128 samples or conditions.
- When `peptides2protein --quant-method maxlfq` builds peptide species from
  `PeptideSequence` and `PrecursorCharge`, it skips Parquet rows with an empty
  sequence, as it does for CSV input. Such a row formed a species of its own
  before.
- Python commands and the Python API read the identifier column of CSV inputs
  as text, so identifiers such as `001` and `NA` are kept.
- `mokume plot tsne` reads its input files in name order, projects on
  min(30, samples - 1, proteins that vary) principal components and embeds
  with a perplexity of min(30, (samples - 1) / 3) and a fixed seed. It fails
  with fewer than three samples or two proteins that vary across them.
- The MCP `inspect_dataset` tool reports how many matrix proteins the peptide
  count table matches and how many take the default count of one.
- The `tissuemap` extra requires PyYAML and scikit-learn.
- Repeated piBAQ runs on the same input give identical output, with
  `--normalize` and the proteomic ruler as well. The peptide intensities of a
  protein family and the protein values of a sample were summed in hash-map
  order before, so the results could differ in the last digits.

### Added

- `quantify features2sites`: TMT site-level log2 ratios. The
  `modification_candidates` of QPX PSM files (such as onsite output) are joined
  to the features on the PSM's `feature_id`, or through the feature's
  `psm_ids`. Each peptide is placed on the PSM row's `anchor_protein` when it
  is non-null, or on the feature's `anchor_protein` otherwise. PSMs with LucXor
  scores pass at `--max-local-flr` (default 0.01); without them, each site
  placed by the candidate `probability` (such as onsite `--score phosphors`
  or andes IPF) must have a probability of at least `--min-site-probability`
  (default 0.75).
  A modification that a PSM lists without candidates (quantms without onsite,
  andes single placements) is placed only when the SDRF modification
  parameters of the PSM's data file leave it no other position on the peptide,
  and not when the PSM's run is not a data file of the SDRF. `Protein N-term`
  and `Protein C-term` rules allow a peptide terminus only where the peptide
  starts or ends its anchor protein, the N-terminus also after an initiator
  methionine. By default, each sample's precursor log2 ratios are centred by
  their median within each plex (`--ratio-normalization none` skips
  centring). A precursor measured in several plexes takes the median of its
  plex ratios. A site's ratio is the median of its precursor ratios.
  The reference and plex options are those of `--quant-method ratio`.
- `features2proteins --quant-method ratio` accepts `--irs-sdrf-column` with
  `--irs-sdrf-value` to choose the reference channel, so a SILAC run can use
  `comment[label]` = `SILAC light`, or a condition column for label-swapped
  runs, and `--irs-plex-column` to set the plexes.
- `features2proteins --ratio-normalization median` subtracts from each
  sample's peptide log2 ratios their median before the protein median, which
  removes the mixing error of a SILAC run; the default `none` keeps the
  previous output.
- `features2proteins --quant-method vref-median`: centres each PSM's reporter
  log2 intensities on their mean and takes the per-channel median over the
  protein's PSMs, with the protein's median PSM level added back, so one bright
  PSM no longer decides the protein profile as it does with `sum`.
- `features2proteins --protein-median-center` scales each sample so that the
  median log2 ratio of its proteins to their mean over the samples is 0, after
  aggregation and IRS. The count methods reject it.
- `features2proteins --transferred-weight` and `peptides2protein
  --weight-column` weigh measurements in MaxLFQ pair medians and in `top<N>`
  selection.
- `features2proteins --run` and `features2peptides --run` take the samples
  from a QPX run view (`run.samples`, matched by exact run and label) instead
  of an SDRF; each sample is its own condition.
- `features2proteins` and `features2peptides` log each SDRF `source name` that
  maps to more than one data file: runs that share a source name are combined
  into one sample, which also changes the normalization of the other samples.
  The message is a warning when two of those runs have the same
  `comment[technical replicate]` and `comment[fraction identifier]`, which
  usually means a duplicated name, and INFO otherwise. The output does not
  change.
- `features2proteins --shared-peptides razor` counts each shared feature row
  for the protein group in that row instead of dropping it. The default `drop`
  still leaves them out.

### Removed

- Unused 0.1.0 helpers: `get_log_file_path`, `handle_nonstandard_aa`,
  `SummarizationMethod.pandas_agg_func` and the `GLOBALMEDIAN` and
  `CONDITIONMEDIAN` constants.
- The 0.1.0 Python computation API: the `mokume.quantification` method classes
  (`TopNQuantification`, `MaxLFQQuantification`, ...), the
  `mokume.normalization` feature, peptide and protein normalizers,
  `mokume.imputation` (`impute_missing_values`), `mokume.model`, `mokume.data`,
  `mokume.preprocessing`, `mokume.postprocessing`, `mokume.summarization`,
  `mokume.core.write_queue` and the `mokume_cli` entry point. The Rust kernel
  computes these steps; reach it through the `mokume` command, keyword wrappers
  such as `mokume.features2proteins(...)`, or the matrix-level
  `normalize_matrix`, `impute_matrix` and `differential_expression` calls.
  `mokume.impute` runs the Rust imputers on a wide protein-matrix CSV or
  DataFrame on the log2 scale, where nonpositive intensities count as missing.
  `missforest` imputation has no Rust counterpart and is removed.
