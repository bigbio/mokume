mod finish;
mod ingest;
use crate::accessions::register_contextual_peptide;
use crate::aggregation::{AggregationMeasurement, FeatureAggregation};
use crate::exports::IntermediateExports;
use crate::technical_replicates::{ReplicatedSamples, TechnicalReplicate};
use crate::{
    HashMap, HashSet, PeptideId, PreprocessingFilterConfig, ProteinId, Receiver, Regex, Result,
    RunId, SampleId, ScanMeasures, StringIdRegistry,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct CellKey {
    pub(crate) protein: ProteinId,
    pub(crate) sample: SampleId,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct PeptideCellKey {
    pub(crate) protein: ProteinId,
    pub(crate) sample: SampleId,
    pub(crate) peptide: PeptideId,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct RunQcKey {
    pub(crate) sample: String,
    pub(crate) technical_replicate: i64,
}

/// Key for the DirectLFQ ion table: one entry per (protein, canonical
/// sequence, sample), holding the summed linear intensity. DirectLFQ's "ion"
/// is the bare sequence, so this keys on the canonical peptide id.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct DirectLfqCellKey {
    pub(crate) protein: ProteinId,
    pub(crate) canonical: PeptideId,
    pub(crate) sample: SampleId,
}

#[derive(Debug)]
pub(crate) struct FeatureToProteinState {
    pub(crate) proteins: StringIdRegistry<ProteinId>,
    peptides: StringIdRegistry<PeptideId>,
    canonical_peptides: StringIdRegistry<PeptideId>,
    conditions: StringIdRegistry<u32>,
    loading_contexts: HashMap<(u32, u32), u32>,
    pub(crate) contextual: ContextualIds,
    pub(crate) samples: StringIdRegistry<SampleId>,
    pub(crate) index: PeptideIndex,
    pub(crate) export_rows: IntermediateExports,
    pub(crate) aggregation: FeatureAggregation,
    replicated_samples: ReplicatedSamples,
    pub(crate) accepted_features: usize,
    pub(crate) accepted_measurements: usize,
    /// Exact protein accessions to drop (`--remove_ids`). A feature is rejected
    /// when any parsed accession matches an entry. Empty on
    /// the protein pipeline, which has no `--remove_ids` option.
    pub(crate) remove_protein_ids: HashSet<String>,
    /// Per-`(ProteinName, canonical sequence)` distinct-sample tracking for the
    /// `features2peptides` low-frequency filter. `None` disables tracking (the
    /// protein pipeline and `features2peptides` without
    /// `--remove-low-frequency-peptides`).
    pub(crate) low_frequency: Option<LowFrequencyTracker>,
    /// Keep non-unique peptide rows: `features2proteins --shared-peptides razor`
    /// or `features2peptides --keep-shared-peptides`. piBAQ keeps them
    /// regardless (`keeps_shared_peptides`).
    pub(crate) keep_shared_peptides: bool,
    /// Opt-in `features2peptides` filters (`--filter-config` / `--filter-*`).
    /// `None` keeps default load-time filtering. Per-row filters run during
    /// ingest, before the per-`(protein, sample)` unique-peptide gate.
    pub(crate) peptide_filters: Option<PreprocessingFilterConfig>,
    /// Protein groups that pass an explicitly requested protein-group q-value
    /// cutoff. `None` means no protein FDR filter was requested; `Some` is
    /// populated by a source pre-pass so every row of a passing protein group is
    /// retained.
    pub(crate) protein_fdr_allowed: Option<HashSet<String>>,
    /// `(sample, technical replicate)` runs dropped by the Run-QC group filters
    /// (total intensity, feature and protein counts, and missing rate).
    /// Computed in a pre-pass. The normalization median is computed before
    /// Run-QC.
    pub(crate) run_qc_excluded_runs: HashSet<RunQcKey>,
    /// Precompiled `exclude_sequence_patterns` from the `features2peptides`
    /// filter configuration. Applied during ingest, after the median pre-pass.
    pub(crate) excluded_sequence_regexes: Vec<Regex>,
    /// Inclusive per-sample quantile bounds on raw intensity. Computed on rows
    /// that pass the per-protein `min_unique` gate. Empty unless
    /// `quantile_lower > 0` or `quantile_upper < 1`. Applied after the median
    /// pre-pass.
    pub(crate) quantile_bounds: HashMap<String, (f64, f64)>,
    /// `(sample, ProteinName, PeptideCanonical)` triples dropped by the
    /// CV filter. Within one sample, a
    /// canonical whose raw intensities have a coefficient of variation (ddof = 1)
    /// strictly greater than `cv_threshold` is removed (a `NaN`/`None` CV --
    /// single measurement or non-positive mean -- passes). Computed in the same
    /// pre-pass as the quantile bounds, which use the CV survivors. Empty unless
    /// `cv_threshold` is set.
    pub(crate) cv_dropped: HashSet<(String, String, String)>,
    /// A replicate agreement threshold above one rejects every feature because
    /// each filter group contains only one sample.
    pub(crate) replicate_agreement_wipes_all: bool,
    /// Source rows seen so far, accepted or not. Numbers each feature's row, so
    /// the reporter channels of one row (one PSM) stay together.
    pub(crate) feature_rows: u64,
    /// vref-median only.
    vref_runs: Option<RowRuns>,
}

/// The runs seen so far and that of the current source row.
#[derive(Debug)]
struct RowRuns {
    names: StringIdRegistry<RunId>,
    current: RunId,
}

/// Per-peptide canonical lookups and the unique canonical peptides of each
/// (protein, sample) cell, filled by ingest.
#[derive(Debug, Default)]
pub(crate) struct PeptideIndex {
    peptide_to_canonical: HashMap<PeptideId, PeptideId>,
    peptide_to_contextual_canonical: HashMap<PeptideId, PeptideId>,
    unique_peptides: HashMap<CellKey, HashSet<PeptideId>>,
}

impl PeptideIndex {
    fn add(&mut self, record: &IngestRecord, contextual: bool) {
        self.peptide_to_canonical
            .entry(record.peptide)
            .or_insert(record.canonical);
        if contextual {
            self.peptide_to_contextual_canonical
                .entry(record.peptide)
                .or_insert(record.contextual_canonical);
        }
        self.unique_peptides
            .entry(CellKey {
                protein: record.protein,
                sample: record.sample,
            })
            .or_default()
            .insert(record.canonical);
    }

    pub(crate) fn add_batches(&mut self, batches: Receiver<Vec<IngestRecord>>, contextual: bool) {
        for batch in batches {
            for record in &batch {
                self.add(record, contextual);
            }
        }
    }
}

/// Peptide and canonical peptide ids within a loading context, numbered in
/// first-seen order.
#[derive(Debug, Default)]
pub(crate) struct ContextualIds {
    peptides: HashMap<(PeptideId, u32), PeptideId>,
    canonical_peptides: HashMap<(PeptideId, u32), PeptideId>,
}

impl ContextualIds {
    /// Replace the record's peptide ids by their ids within its pending
    /// loading context, if any.
    pub(crate) fn resolve(&mut self, record: &mut IngestRecord, canonical: bool) -> Result<()> {
        let Some(context) = record.context.take() else {
            return Ok(());
        };
        record.peptide =
            register_contextual_peptide(&mut self.peptides, (record.peptide, context), "peptide")?;
        if canonical {
            record.contextual_canonical = register_contextual_peptide(
                &mut self.canonical_peptides,
                (record.canonical, context),
                "contextual canonical peptide",
            )?;
        }
        Ok(())
    }
}

/// The ids of one accepted feature: all the aggregation and the peptide index
/// need once ingest has resolved its names and filters.
#[derive(Debug, Clone, Copy)]
pub(crate) struct IngestRecord {
    protein: ProteinId,
    sample: SampleId,
    peptide: PeptideId,
    canonical: PeptideId,
    contextual_canonical: PeptideId,
    species: PeptideId,
    /// Loading context whose peptide ids [`ContextualIds::resolve`] has yet
    /// to assign.
    context: Option<u32>,
    intensity: f64,
    /// Quantified by match-between-runs without an identification in its run.
    transferred: bool,
    /// Source row of the feature (see [`FeatureToProteinState::feature_rows`]).
    row: u64,
    run: RunId,
    measures: ScanMeasures,
}

impl IngestRecord {
    pub(crate) fn measurement<'a>(
        &self,
        ion_name: &'a str,
        sample_name: &'a str,
        data_file: &'a str,
        label: Option<&'a str>,
        replicate: Option<TechnicalReplicate>,
    ) -> AggregationMeasurement<'a> {
        AggregationMeasurement {
            protein: self.protein,
            sample: self.sample,
            peptide: self.peptide,
            canonical: self.canonical,
            species: self.species,
            intensity: self.intensity,
            ion_name,
            sample_name,
            data_file,
            label,
            transferred: self.transferred,
            replicate,
            row: self.row,
            run: self.run,
            measures: self.measures,
        }
    }
}

/// Replicate metadata is carried only for measurements that need it.
pub(crate) struct IngestBatch {
    pub(crate) records: Vec<IngestRecord>,
    pub(crate) replicates: Vec<(usize, TechnicalReplicate)>,
}

impl IngestBatch {
    pub(crate) fn with_capacity(capacity: usize) -> Self {
        Self {
            records: Vec::with_capacity(capacity),
            replicates: Vec::new(),
        }
    }

    fn push(&mut self, record: IngestRecord, replicate: Option<TechnicalReplicate>) {
        if let Some(replicate) = replicate {
            self.replicates.push((self.records.len(), replicate));
        }
        self.records.push(record);
    }
}

/// Tracks, per `(ProteinName, canonical sequence)`, the distinct samples in
/// which a peptide is observed, plus the total distinct sample count. Counts
/// use the joined protein-group name and only features that pass ingest filters.
#[derive(Debug, Default)]
pub(crate) struct LowFrequencyTracker {
    peptide_samples: HashMap<(String, String), HashSet<SampleId>>,
    all_samples: HashSet<SampleId>,
}

impl LowFrequencyTracker {
    const LOW_FREQUENCY_PERCENTAGE: f64 = 0.2;

    fn observe(&mut self, protein_name: &str, sequence: &str, sample: SampleId) {
        self.all_samples.insert(sample);
        self.peptide_samples
            .entry((protein_name.to_owned(), sequence.to_owned()))
            .or_default()
            .insert(sample);
    }

    /// Drop protein/peptide pairs observed in fewer than 20% of samples.
    /// Skip the filter when there is at most one sample.
    fn low_frequency_peptides(&self) -> HashSet<(String, String)> {
        if self.all_samples.len() <= 1 {
            return HashSet::new();
        }
        let threshold = Self::LOW_FREQUENCY_PERCENTAGE * self.all_samples.len() as f64;
        self.peptide_samples
            .iter()
            .filter(|(_, samples)| (samples.len() as f64) < threshold)
            .map(|(key, _)| key.clone())
            .collect()
    }
}
