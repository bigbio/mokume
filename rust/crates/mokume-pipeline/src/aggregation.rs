pub(crate) mod coisolation;
mod feature;
pub(crate) mod maxlfq;
pub(crate) mod vref;
pub(crate) mod weights;
use std::sync::Arc;

use crate::aggregation::coisolation::Coisolation;
use crate::peptide_normalization::push_peptide_max;
use crate::plex::RunPlexes;
use crate::protein_matrix::ProteinValues;
use crate::solvers::DirectLfqCells;
use crate::state::{CellKey, PeptideCellKey};
use crate::technical_replicates::{ReplicateMaxima, TechnicalReplicate};
use crate::{
    BTreeSet, HashMap, HashSet, PathBuf, PeptideId, PibaqFamilyRows, PibaqSharedMode, ProteinId,
    QuantMethod, RunCellKey, RunId, RunNormalizationTransform, SampleId, ScanMeasures,
};
pub(crate) use vref::VrefMedianAggregation;

/// What an aggregation hands over to the protein matrix.
pub(crate) struct RolledUp {
    pub(crate) values: ProteinValues,
    /// Each cell's precision, for `cell_precision`.
    pub(crate) precision: HashMap<CellKey, f64>,
    pub(crate) coisolation: Option<Coisolation>,
}

#[derive(Debug)]
pub(crate) enum FeatureAggregation {
    Sum(PeptideIntensities),
    Median(PeptideIntensities),
    Abd(PeptideIntensities),
    PeptideCount(PeptideIntensities),
    Pibaq(Box<PibaqFeatureAggregation>),
    Ratio(RatioAggregation),
    VrefMedian(VrefMedianAggregation),
    TopN {
        topn: usize,
        cells: PeptideIntensities,
        /// Weights keyed like `cells` when transferred features are
        /// down-weighted: selection then takes identified peptides first.
        weights: Option<FeatureWeights>,
    },
    Lfq {
        method: QuantMethod,
        /// DirectLFQ alone performs hierarchical sample/ion alignment.
        route_to_directlfq: bool,
        maxlfq_min_ratio_count: usize,
        stabilize: bool,
        directlfq_min_nonan: usize,
        directlfq_num_samples_quadratic: usize,
        directlfq_normalize_samples: bool,
        /// Contextual ion intensities. MaxLFQ preserves modification and charge;
        /// DirectLFQ collapses them into canonical peptide traces.
        traces: MaxLfqFeatureAggregation,
        /// Also estimate each cell's quantification precision for
        /// `--de-precision-weights`.
        cell_precision: bool,
        /// Populated only when DirectLFQ ion export runs before matrix
        /// materialization, avoiding a second solver pass.
        cached_directlfq: Option<DirectLfqCells>,
    },
}

impl FeatureAggregation {
    pub(crate) fn uses_replicate_maxima(&self) -> bool {
        match self {
            Self::Ratio(ratio) => ratio.fraction_merge == RatioFractionMerge::Max,
            Self::VrefMedian(_) => false,
            _ => true,
        }
    }

    pub(crate) fn merge_replicates(&mut self) {
        match self {
            Self::Sum(cells)
            | Self::Median(cells)
            | Self::Abd(cells)
            | Self::PeptideCount(cells)
            | Self::TopN { cells, .. } => cells.merge_replicates(),
            Self::Lfq { traces, .. } => traces.ion_cells.merge_replicates(),
            Self::Pibaq(pibaq) => pibaq.merge_replicates(),
            Self::Ratio(_) | Self::VrefMedian(_) => {}
        }
    }
}

pub(crate) type PeptideCells = HashMap<CellKey, HashMap<PeptideId, f64>>;

#[derive(Debug, Default)]
pub(crate) struct PeptideIntensities {
    pub(crate) cells: PeptideCells,
    replicate_maxima: ReplicateMaxima<PeptideCellKey, 1>,
}

impl PeptideIntensities {
    fn push(&mut self, cell: CellKey, measurement: AggregationMeasurement<'_>) {
        let peptide = measurement.peptide;
        let intensity = measurement.intensity;
        if let Some(replicate) = measurement.replicate {
            let key = PeptideCellKey {
                protein: cell.protein,
                sample: cell.sample,
                peptide,
            };
            // The single-replicate cells have the same zero floor in push_peptide_max.
            self.replicate_maxima
                .push(key, replicate, [0.0_f64.max(intensity)]);
        } else {
            push_peptide_max(&mut self.cells, cell, peptide, intensity);
        }
    }

    fn merge_replicates(&mut self) {
        for (key, [intensity]) in self.replicate_maxima.take_means() {
            let cell = CellKey {
                protein: key.protein,
                sample: key.sample,
            };
            push_peptide_max(&mut self.cells, cell, key.peptide, intensity);
        }
    }
}

#[derive(Debug, Default)]
pub(crate) struct MaxLfqFeatureAggregation {
    pub(crate) ion_cells: PeptideIntensities,
    /// Present when transferred features are down-weighted.
    pub(crate) weights: Option<Box<TraceWeights>>,
    pub(crate) ion_to_canonical: HashMap<PeptideId, PeptideId>,
    pub(crate) ion_to_species: HashMap<PeptideId, PeptideId>,
    pub(crate) peptide_traces: HashMap<PeptideCellKey, f64>,
}

/// Weights keyed like `ion_cells`, and those of `peptide_traces` once the
/// ions are collapsed into traces.
#[derive(Debug)]
pub(crate) struct TraceWeights {
    ions: FeatureWeights,
    traces: HashMap<PeptideCellKey, f64>,
}

impl TraceWeights {
    /// Move the ion weights onto traces through `mapping`, as
    /// [`MaxLfqFeatureAggregation::collapse_ions`] moves the ion cells.
    fn collapse_ions(&mut self, mapping: &HashMap<PeptideId, PeptideId>) {
        for (cell, peptides) in std::mem::take(&mut self.ions.cells) {
            for (peptide, weight) in collapse_weights(peptides, mapping) {
                let key = PeptideCellKey {
                    protein: cell.protein,
                    sample: cell.sample,
                    peptide,
                };
                self.traces.insert(key, weight);
            }
        }
    }
}

/// Feature weights of a quantification that down-weights transferred
/// features (`--transferred-weight`); identified features weigh 1. A peptide
/// observed more than once in a cell keeps its largest weight.
#[derive(Debug)]
pub(crate) struct FeatureWeights {
    transferred: f64,
    cells: HashMap<CellKey, HashMap<PeptideId, f64>>,
}

impl FeatureWeights {
    fn new(transferred: f64) -> Self {
        Self {
            transferred,
            cells: HashMap::new(),
        }
    }

    fn push(&mut self, cell: CellKey, peptide: PeptideId, transferred: bool) {
        let weight = if transferred { self.transferred } else { 1.0 };
        let current = self
            .cells
            .entry(cell)
            .or_default()
            .entry(peptide)
            .or_insert(weight);
        *current = current.max(weight);
    }

    /// Rekey every cell like peptide cells collapsed through `mapping`.
    fn collapse(&mut self, mapping: &HashMap<PeptideId, PeptideId>) {
        for peptides in self.cells.values_mut() {
            *peptides = collapse_weights(std::mem::take(peptides), mapping);
        }
    }

    /// Remove one cell's weights, collapsed through `mapping`.
    fn take_cell(
        &mut self,
        cell: &CellKey,
        mapping: &HashMap<PeptideId, PeptideId>,
    ) -> HashMap<PeptideId, f64> {
        collapse_weights(self.cells.remove(cell).unwrap_or_default(), mapping)
    }
}

/// [`collapse_to_canonical`] for weights: merged peptides keep the largest.
fn collapse_weights(
    peptides: HashMap<PeptideId, f64>,
    mapping: &HashMap<PeptideId, PeptideId>,
) -> HashMap<PeptideId, f64> {
    let mut collapsed = HashMap::with_capacity(peptides.len());
    for (peptide, weight) in peptides {
        let key = mapping.get(&peptide).copied().unwrap_or(peptide);
        let current = collapsed.entry(key).or_insert(weight);
        *current = current.max(weight);
    }
    collapsed
}

#[derive(Debug)]
pub(crate) struct PibaqAggregation {
    pub(crate) accession_peptides: HashMap<String, HashSet<String>>,
    pub(crate) peptide_accessions: HashMap<String, HashSet<String>>,
    pub(crate) families: Vec<ProteinFamily>,
    pub(crate) peptide_names: HashMap<PeptideId, String>,
    pub(crate) observations: HashMap<PeptideSampleKey, f64>,
    pub(crate) min_anchors: usize,
    /// piBAQ `--high-anchor-threshold` affects only the `EvidenceLevel`
    /// annotation via [`classify_evidence`].
    pub(crate) high_anchor_threshold: usize,
    /// Per-canonical monoisotopic molecular weight, populated only when the
    /// caller requests TPA (`peptides2protein --tpa`). `None` leaves the piBAQ
    /// path untouched for every other consumer.
    pub(crate) mw_map: Option<HashMap<String, f64>>,
    /// Digest `max_aa`, used only to classify dropped observed peptides.
    pub(crate) digest_max_aa: Option<usize>,
    pub(crate) contaminant_twins: HashMap<String, String>,
    pub(crate) shared_mode: PibaqSharedMode,
    pub(crate) family_rows: PibaqFamilyRows,
    pub(crate) evidence_output: Option<PathBuf>,
}

#[derive(Debug)]
pub(crate) struct PibaqFeatureAggregation {
    pub(crate) core: PibaqAggregation,
    pub(crate) ion_observations: HashMap<PeptideSampleKey, f64>,
    pub(crate) replicate_maxima: ReplicateMaxima<PeptideSampleKey, 1>,
    pub(crate) ion_to_canonical: HashMap<PeptideId, PeptideId>,
    pub(crate) canonical_names: HashMap<PeptideId, String>,
}

#[derive(Debug)]
pub(crate) struct RatioAggregation {
    pub(crate) records: Vec<RatioPsm>,
    pub(crate) replicate_maxima: ReplicateMaxima<RatioPsmKey, 1>,
    pub(crate) sample_names: HashMap<SampleId, String>,
    pub(crate) reference_samples: HashSet<(String, u32)>,
    /// What selected the reference samples, for messages.
    pub(crate) reference_source: String,
    /// Leave out the samples of a plex without a measured reference sample
    /// instead of failing.
    pub(crate) drop_plexes_without_reference: bool,
    /// The plex of each (data file, label) channel.
    pub(crate) plexes: Arc<RunPlexes>,
    /// Plex lookups cached by the SDRF record's original data file and label.
    pub(crate) channel_plexes: HashMap<String, HashMap<String, Option<u32>>>,
    /// The (sample, plex) pairs with data.
    pub(crate) measured: HashSet<(SampleId, u32)>,
    /// The (`source name`, data file, label) channels with data but no plex.
    pub(crate) without_plex: BTreeSet<(String, String, String)>,
    pub(crate) fraction_merge: RatioFractionMerge,
    pub(crate) normalization: RatioNormalization,
    pub(crate) min_unique_peptides: usize,
    /// Log2 ratio per (protein, peptide, sample), reduced from `records` once
    /// ingest ends.
    pub(crate) peptide_ratios: HashMap<(ProteinId, PeptideId, SampleId), f64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ProteinFamily {
    pub(crate) family_id: String,
    pub(crate) members: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct PeptideSampleKey {
    pub(crate) peptide: PeptideId,
    pub(crate) sample: SampleId,
}

#[derive(Debug, Clone)]
pub(crate) struct RatioPsm {
    pub(crate) protein: ProteinId,
    /// The peptide whose ratio is the median over its precursors.
    pub(crate) peptide: PeptideId,
    /// The peptidoform and charge measured in both channels of a ratio.
    pub(crate) precursor: PeptideId,
    pub(crate) sample: SampleId,
    pub(crate) plex: u32,
    pub(crate) intensity: f64,
}

/// (protein, peptide, precursor, sample, plex).
pub(crate) type RatioPsmKey = (ProteinId, PeptideId, PeptideId, SampleId, u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RatioFractionMerge {
    Mean,
    Max,
}

/// Centring of each sample's peptide log2 ratios before the protein median.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RatioNormalization {
    None,
    /// Subtract the sample's median peptide log2 ratio, so a ratio offset shared
    /// by the whole sample (a SILAC mixing error, a loading difference to the
    /// reference channel) is removed.
    Median,
}

#[derive(Debug, Default)]
pub(crate) struct IntensityFactors {
    pub(crate) run: HashMap<RunCellKey, RunNormalizationTransform>,
    pub(crate) sample: HashMap<String, f64>,
    /// Channel-IRS scale factors keyed by the QPX run identity. A run is one
    /// TMT plex, so this remains unambiguous when technical-replicate numbers
    /// repeat across mixtures. Empty when IRS is disabled or no reference-
    /// channel rows were found.
    pub(crate) irs_scale_by_run: HashMap<String, f64>,
}

/// Derive `TechReplicate` from the integer after the last underscore or from a
/// plain integer run name. Default to `1` if the run name yields no integer.
pub(crate) fn tech_replicate_of(run_file_name: &str) -> i64 {
    if let Some((_, last)) = run_file_name.rsplit_once('_')
        && let Ok(value) = last.parse::<i64>()
    {
        return value;
    }
    run_file_name.parse::<i64>().unwrap_or(1)
}

impl IntensityFactors {
    pub(crate) fn normalize(&self, intensity: f64, sample: &str, run: &str) -> f64 {
        let sample_factor = self.sample.get(sample).copied().unwrap_or(1.0);
        self.normalize_run(intensity, sample, run) * sample_factor
    }

    pub(crate) fn normalize_run(&self, intensity: f64, sample: &str, run: &str) -> f64 {
        let run_intensity = self
            .run
            .get(&RunCellKey {
                sample: sample.to_owned(),
                run: run.to_owned(),
            })
            .copied()
            .map_or(intensity, |transform| transform.apply(intensity));
        // Apply IRS after run-level normalization and before sample-level
        // normalization. Runs without an IRS factor use 1.0.
        let irs_scale = self.irs_scale_by_run.get(run).copied().unwrap_or(1.0);
        run_intensity * irs_scale
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.run.is_empty() && self.sample.is_empty() && self.irs_scale_by_run.is_empty()
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct AggregationMeasurement<'a> {
    pub(crate) protein: ProteinId,
    pub(crate) sample: SampleId,
    pub(crate) peptide: PeptideId,
    pub(crate) canonical: PeptideId,
    pub(crate) species: PeptideId,
    pub(crate) intensity: f64,
    pub(crate) ion_name: &'a str,
    pub(crate) sample_name: &'a str,
    /// SDRF data file of the measured channel, empty when unknown; only the
    /// ratio method reads it.
    pub(crate) data_file: &'a str,
    pub(crate) label: Option<&'a str>,
    /// Quantified by match-between-runs without an identification in its run.
    pub(crate) transferred: bool,
    pub(crate) replicate: Option<TechnicalReplicate>,
    /// Source row: the reporter channels of one PSM share it.
    pub(crate) row: u64,
    /// Run of the source row; only vref-median reads it.
    pub(crate) run: RunId,
    pub(crate) measures: ScanMeasures,
}
