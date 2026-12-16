use crate::accessions::{
    first_protein_name, peptide_key, protein_group_name, rename_contaminant_twins,
};
use crate::aggregation::{
    AggregationMeasurement, FeatureAggregation, FeatureWeights, MaxLfqFeatureAggregation,
    PeptideCells, PeptideIntensities, PibaqAggregation, PibaqFeatureAggregation, RatioAggregation,
    VrefMedianAggregation,
};
use crate::from_peptides::PibaqDigest;
use crate::normalization_factors::is_unique_feature;
use crate::peptide_normalization::{
    apply_dataset_norm_to_peptide_cells, collapse_to_canonical, sum_peptide_values,
    top_n_intensities, writes_canonical_cells,
};
use crate::protein_matrix::ProteinValues;
use crate::solvers::{
    DirectLfqCells, directlfq_cells, prepare_directlfq_ions, solve_directlfq, write_directlfq_ions,
};
use crate::state::CellKey;
use crate::{
    DirectLfqRetain, FeatureToProteinsConfig, HashMap, HashSet, PeptideId, ProteinId,
    QpxFeatureRecord, QuantMethod, Result, SampleId, SampleNormalizationMethod, SdrfRawTable,
    SdrfTable, StringIdRegistry, direct_lfq_aligned_with, invalid_input, median, median_finite,
};

impl FeatureAggregation {
    pub(crate) fn from_config(
        config: &FeatureToProteinsConfig,
        sdrf: Option<&SdrfTable>,
        raw_sdrf: Option<&SdrfRawTable>,
        pibaq_digest: Option<PibaqDigest>,
    ) -> Result<Self> {
        match config.quantification {
            QuantMethod::Sum | QuantMethod::Intensity => {
                Ok(Self::Sum(PeptideIntensities::default()))
            }
            QuantMethod::Median => Ok(Self::Median(PeptideIntensities::default())),
            QuantMethod::Abd => Ok(Self::Abd(PeptideIntensities::default())),
            QuantMethod::PeptideCount => Ok(Self::PeptideCount(PeptideIntensities::default())),
            QuantMethod::SpectralCount => Err(invalid_input(
                "spectral_count requires the PSM-level aggregation path",
            )),
            QuantMethod::Pibaq => Ok(Self::Pibaq(Box::new(PibaqFeatureAggregation::new(
                PibaqAggregation::from_digest(
                    config,
                    pibaq_digest.ok_or_else(|| {
                        invalid_input("piBAQ requires a runtime pyOpenMS FASTA digest")
                    })?,
                )?,
            )))),
            QuantMethod::Ratio => Ok(Self::Ratio(RatioAggregation::from_config(
                config, sdrf, raw_sdrf,
            )?)),
            QuantMethod::VrefMedian => Ok(Self::VrefMedian(VrefMedianAggregation::default())),
            QuantMethod::TopN => Self::top_n(config),
            QuantMethod::MaxLfq | QuantMethod::DirectLfq => Ok(Self::Lfq {
                method: config.quantification,
                route_to_directlfq: config.quantification == QuantMethod::DirectLfq,
                maxlfq_min_ratio_count: config.maxlfq.min_ratio_count,
                stabilize: config.maxlfq.stabilize,
                directlfq_min_nonan: config.directlfq.min_nonan,
                directlfq_num_samples_quadratic: config.directlfq.num_samples_quadratic,
                directlfq_normalize_samples: config.directlfq.normalize_samples,
                traces: MaxLfqFeatureAggregation::weighted(
                    config
                        .input
                        .transferred_weight
                        .filter(|_| config.quantification == QuantMethod::MaxLfq),
                ),
                cell_precision: config.differential_expression.precision_weights
                    || config.output.export_precision.is_some(),
                cached_directlfq: None,
            }),
        }
    }

    fn top_n(config: &FeatureToProteinsConfig) -> Result<Self> {
        if config.topn_peptides == 0 {
            return Err(invalid_input("topn must be greater than 0"));
        }
        Ok(Self::TopN {
            topn: config.topn_peptides,
            cells: PeptideIntensities::default(),
            weights: config.input.transferred_weight.map(FeatureWeights::new),
        })
    }

    pub(crate) fn push(&mut self, measurement: AggregationMeasurement<'_>) -> Result<()> {
        let cell = CellKey {
            protein: measurement.protein,
            sample: measurement.sample,
        };
        match self {
            Self::Sum(cells)
            | Self::Median(cells)
            | Self::Abd(cells)
            | Self::PeptideCount(cells) => {
                cells.push(cell, measurement);
            }
            Self::Pibaq(pibaq) => {
                pibaq.push(measurement);
            }
            Self::Ratio(ratio) => {
                ratio.push(measurement);
            }
            Self::VrefMedian(vref) => {
                vref.push(measurement);
            }
            Self::TopN { cells, weights, .. } => {
                cells.push(cell, measurement);
                if let Some(weights) = weights {
                    weights.push(cell, measurement.peptide, measurement.transferred);
                }
            }
            Self::Lfq { traces, .. } => {
                traces.push(measurement);
            }
        }
        Ok(())
    }

    pub(crate) fn applies_dataset_normalization(&self) -> bool {
        match self {
            Self::Sum(_)
            | Self::Median(_)
            | Self::Abd(_)
            | Self::PeptideCount(_)
            | Self::TopN { .. }
            | Self::Pibaq(_) => true,
            // MaxLFQ uses explicitly configured normalization on peptide species.
            // DirectLFQ performs its own internal sample normalization.
            Self::Lfq {
                route_to_directlfq, ..
            } => !route_to_directlfq,
            // vref-median centres feature rows; per-sample factors reach it
            // through the ingested intensities instead.
            Self::Ratio(_) | Self::VrefMedian(_) => false,
        }
    }

    /// Apply a dataset-level sample normalization (one that needs the full
    /// protein x sample matrix, not a per-sample factor). Quantile runs
    /// on the canonical peptide cells; piBAQ supports quantile and MaxLFQ supports
    /// quantile and hierarchical on their own structures. Other dataset methods
    /// are gated out before this point.
    pub(crate) fn apply_dataset_normalization(
        &mut self,
        method: SampleNormalizationMethod,
        allowed_cells: &HashSet<CellKey>,
        peptide_to_canonical: &HashMap<PeptideId, PeptideId>,
        samples: &StringIdRegistry<SampleId>,
    ) {
        match self {
            Self::Sum(cells)
            | Self::Median(cells)
            | Self::Abd(cells)
            | Self::PeptideCount(cells)
            | Self::TopN { cells, .. } => {
                apply_dataset_norm_to_peptide_cells(
                    &mut cells.cells,
                    method,
                    allowed_cells,
                    peptide_to_canonical,
                    samples,
                );
            }
            Self::Pibaq(pibaq) => {
                if method == SampleNormalizationMethod::Quantile {
                    pibaq.apply_quantile_normalization();
                }
            }
            Self::Lfq {
                route_to_directlfq: false,
                traces,
                ..
            } => match method {
                SampleNormalizationMethod::Quantile => {
                    traces.apply_quantile_normalization(allowed_cells);
                }
                SampleNormalizationMethod::Hierarchical => {
                    traces.apply_hierarchical_normalization(allowed_cells, samples);
                }
                _ => {}
            },
            Self::Ratio(_) | Self::VrefMedian(_) | Self::Lfq { .. } => {}
        }
        self.collapse_top_n_weights(method, peptide_to_canonical);
    }

    /// Top-N weights follow its cells onto canonical peptides.
    fn collapse_top_n_weights(
        &mut self,
        method: SampleNormalizationMethod,
        peptide_to_canonical: &HashMap<PeptideId, PeptideId>,
    ) {
        if let Self::TopN {
            weights: Some(weights),
            ..
        } = self
            && writes_canonical_cells(method)
        {
            weights.collapse(peptide_to_canonical);
        }
    }

    pub(crate) fn write_intermediate_exports(
        &mut self,
        config: &FeatureToProteinsConfig,
        proteins: &StringIdRegistry<ProteinId>,
        canonical_peptides: &StringIdRegistry<PeptideId>,
        samples: &StringIdRegistry<SampleId>,
        allowed_cells: &HashSet<CellKey>,
    ) -> Result<()> {
        let Self::Lfq {
            method: QuantMethod::DirectLfq,
            directlfq_min_nonan,
            directlfq_num_samples_quadratic,
            directlfq_normalize_samples,
            traces,
            cell_precision,
            cached_directlfq,
            ..
        } = self
        else {
            return Ok(());
        };
        let Some(path) = config.output.export_ions.as_deref() else {
            return Ok(());
        };

        let mut prepared = prepare_directlfq_ions(
            traces.directlfq_sums(),
            allowed_cells,
            proteins,
            canonical_peptides,
            samples,
        );
        let result = direct_lfq_aligned_with(
            std::mem::take(&mut prepared.ions),
            *directlfq_min_nonan,
            *directlfq_num_samples_quadratic,
            *directlfq_normalize_samples,
            DirectLfqRetain::ions(*cell_precision),
        );
        write_directlfq_ions(
            path,
            &result.normalized_ions,
            &prepared,
            proteins,
            canonical_peptides,
            samples,
        )?;
        *cached_directlfq = Some(directlfq_cells(result, &prepared));
        Ok(())
    }

    /// piBAQ only: rename `CONTAM_` twins of digest accessions to the non-contaminant entry.
    pub(crate) fn resolve_contaminant_twins(&self, protein_group: &str) -> Option<String> {
        let Self::Pibaq(pibaq) = self else {
            return None;
        };
        rename_contaminant_twins(protein_group, &pibaq.core.contaminant_twins)
    }

    pub(crate) fn keeps_shared_peptides(&self) -> bool {
        matches!(self, Self::Pibaq(_))
    }

    /// The same method without data, for a pipelined ingest: it answers
    /// ingest's per-feature queries while this one is filled on a worker
    /// thread. `None` for piBAQ and Ratio, whose `push` reads names.
    pub(crate) fn empty_like(&self) -> Option<Self> {
        Some(match self {
            Self::Sum(_) => Self::Sum(PeptideIntensities::default()),
            Self::Median(_) => Self::Median(PeptideIntensities::default()),
            Self::Abd(_) => Self::Abd(PeptideIntensities::default()),
            Self::PeptideCount(_) => Self::PeptideCount(PeptideIntensities::default()),
            Self::VrefMedian(_) => Self::VrefMedian(VrefMedianAggregation::default()),
            Self::TopN { topn, weights, .. } => Self::TopN {
                topn: *topn,
                cells: PeptideIntensities::default(),
                weights: weights
                    .as_ref()
                    .map(|weights| FeatureWeights::new(weights.transferred)),
            },
            Self::Lfq {
                method,
                route_to_directlfq,
                maxlfq_min_ratio_count,
                stabilize,
                directlfq_min_nonan,
                directlfq_num_samples_quadratic,
                directlfq_normalize_samples,
                traces,
                cell_precision,
                ..
            } => Self::Lfq {
                method: *method,
                route_to_directlfq: *route_to_directlfq,
                maxlfq_min_ratio_count: *maxlfq_min_ratio_count,
                stabilize: *stabilize,
                directlfq_min_nonan: *directlfq_min_nonan,
                directlfq_num_samples_quadratic: *directlfq_num_samples_quadratic,
                directlfq_normalize_samples: *directlfq_normalize_samples,
                traces: MaxLfqFeatureAggregation::weighted(
                    traces
                        .weights
                        .as_ref()
                        .map(|weights| weights.ions.transferred),
                ),
                cell_precision: *cell_precision,
                cached_directlfq: None,
            },
            Self::Pibaq(_) | Self::Ratio(_) => return None,
        })
    }

    pub(crate) fn preserves_loading_rows(&self) -> bool {
        matches!(
            self,
            Self::Sum(_)
                | Self::Median(_)
                | Self::Abd(_)
                | Self::PeptideCount(_)
                | Self::TopN { .. }
                | Self::Lfq { .. }
        )
    }

    pub(crate) fn preserves_contextual_canonical_rows(&self) -> bool {
        matches!(
            self,
            Self::Median(_) | Self::Abd(_) | Self::PeptideCount(_) | Self::TopN { .. }
        )
    }

    pub(crate) fn peptide_key(&self, feature: &QpxFeatureRecord) -> String {
        match self {
            Self::Ratio(_) => feature.sequence.clone(),
            _ => peptide_key(feature),
        }
    }

    pub(crate) fn protein_name(&self, feature: &QpxFeatureRecord) -> Option<String> {
        match self {
            // Ratio retains its first-accession contract for unique rows. LFQ
            // methods, and Ratio for the shared rows that `--shared-peptides
            // razor` keeps, use the complete protein group, matching the
            // peptide intermediate.
            Self::Ratio(_) if is_unique_feature(feature) => {
                first_protein_name(&feature.protein_accessions)
            }
            _ => protein_group_name(&feature.protein_accessions),
        }
    }

    /// The protein values and, for `cell_precision`, each cell's precision.
    pub(crate) fn finalize(
        self,
        allowed_cells: &HashSet<CellKey>,
        proteins: &mut StringIdRegistry<ProteinId>,
        peptide_to_canonical: &HashMap<PeptideId, PeptideId>,
        canonical_peptides: &StringIdRegistry<PeptideId>,
        samples: &StringIdRegistry<SampleId>,
    ) -> Result<(ProteinValues, HashMap<CellKey, f64>)> {
        let rollup = CellRollup::new(allowed_cells, peptide_to_canonical);
        let values = match self {
            Self::Sum(cells) => rollup.sum(cells.cells),
            Self::Median(cells) => rollup.canonical(cells.cells, canonical_median),
            Self::Abd(cells) => rollup.canonical(cells.cells, abundance),
            Self::PeptideCount(cells) => rollup.canonical(cells.cells, canonical_count),
            Self::Pibaq(pibaq) => pibaq.finalize(proteins)?,
            Self::Ratio(ratio) => ratio.finalize()?,
            Self::VrefMedian(vref) => vref.finalize(allowed_cells)?,
            Self::TopN {
                topn,
                cells,
                weights,
            } => rollup.top_n(cells.cells, weights, topn),
            Self::Lfq {
                route_to_directlfq,
                maxlfq_min_ratio_count,
                stabilize,
                directlfq_min_nonan,
                directlfq_num_samples_quadratic,
                directlfq_normalize_samples,
                traces,
                cell_precision,
                cached_directlfq,
                ..
            } => {
                let lfq = LfqFinish {
                    route_to_directlfq,
                    maxlfq_min_ratio_count,
                    stabilize,
                    cell_precision,
                    directlfq_min_nonan,
                    directlfq_num_samples_quadratic,
                    directlfq_normalize_samples,
                    cached_directlfq,
                };
                return lfq.finish(traces, allowed_cells, proteins, canonical_peptides, samples);
            }
        };
        Ok((ProteinValues::Cells(values), HashMap::new()))
    }
}

struct CellRollup<'a> {
    allowed_cells: &'a HashSet<CellKey>,
    peptide_to_canonical: &'a HashMap<PeptideId, PeptideId>,
}

impl<'a> CellRollup<'a> {
    fn new(
        allowed_cells: &'a HashSet<CellKey>,
        peptide_to_canonical: &'a HashMap<PeptideId, PeptideId>,
    ) -> Self {
        Self {
            allowed_cells,
            peptide_to_canonical,
        }
    }

    fn sum(&self, cells: PeptideCells) -> HashMap<CellKey, f64> {
        cells
            .into_iter()
            .filter_map(|(key, peptides)| {
                self.allowed_cells
                    .contains(&key)
                    .then(|| (key, sum_peptide_values(&peptides)))
            })
            .collect()
    }

    fn canonical(
        &self,
        cells: PeptideCells,
        mut collect_value: impl FnMut(CellKey, HashMap<PeptideId, f64>) -> Option<f64>,
    ) -> HashMap<CellKey, f64> {
        cells
            .into_iter()
            .filter_map(|(key, peptides)| {
                if !self.allowed_cells.contains(&key) {
                    return None;
                }
                let canonical = collapse_to_canonical(peptides, self.peptide_to_canonical);
                collect_value(key, canonical).map(|value| (key, value))
            })
            .collect()
    }

    fn top_n(
        &self,
        cells: PeptideCells,
        mut weights: Option<FeatureWeights>,
        topn: usize,
    ) -> HashMap<CellKey, f64> {
        self.canonical(cells, |key, canonical| {
            let weights = weights
                .as_mut()
                .map(|weights| weights.take_cell(&key, self.peptide_to_canonical));
            let selected = top_n_intensities(canonical, weights.as_ref(), topn);
            if selected.is_empty() {
                return None;
            }
            Some(selected.iter().sum::<f64>() / selected.len() as f64)
        })
    }
}

fn abundance(_: CellKey, canonical: HashMap<PeptideId, f64>) -> Option<f64> {
    let mut log2_intensities = canonical
        .into_values()
        .filter(|value| value.is_finite() && *value > 0.0)
        .map(f64::log2)
        .collect::<Vec<_>>();
    median_finite(&mut log2_intensities)
}

fn canonical_median(_: CellKey, canonical: HashMap<PeptideId, f64>) -> Option<f64> {
    median(&mut canonical.into_values().collect::<Vec<_>>())
}

fn canonical_count(_: CellKey, canonical: HashMap<PeptideId, f64>) -> Option<f64> {
    Some(canonical.len() as f64)
}

struct LfqFinish {
    route_to_directlfq: bool,
    maxlfq_min_ratio_count: usize,
    stabilize: bool,
    cell_precision: bool,
    directlfq_min_nonan: usize,
    directlfq_num_samples_quadratic: usize,
    directlfq_normalize_samples: bool,
    cached_directlfq: Option<DirectLfqCells>,
}

impl LfqFinish {
    fn finish(
        self,
        traces: MaxLfqFeatureAggregation,
        allowed_cells: &HashSet<CellKey>,
        proteins: &StringIdRegistry<ProteinId>,
        canonical_peptides: &StringIdRegistry<PeptideId>,
        samples: &StringIdRegistry<SampleId>,
    ) -> Result<(ProteinValues, HashMap<CellKey, f64>)> {
        if !self.route_to_directlfq {
            return traces.into_protein_values(
                allowed_cells,
                proteins,
                samples,
                self.maxlfq_min_ratio_count,
                self.stabilize,
                self.cell_precision,
            );
        }
        let (values, precision) = if let Some(cached) = self.cached_directlfq {
            cached
        } else {
            let prepared = prepare_directlfq_ions(
                traces.into_directlfq_sums(),
                allowed_cells,
                proteins,
                canonical_peptides,
                samples,
            );
            solve_directlfq(
                prepared,
                self.directlfq_min_nonan,
                self.directlfq_num_samples_quadratic,
                self.directlfq_normalize_samples,
                self.cell_precision,
            )
        };
        Ok((ProteinValues::Rows(values), precision))
    }
}
