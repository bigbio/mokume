//! `vref-median`: protein values from the median of feature log2 ratios to a
//! per-feature virtual reference.
//!
//! A feature row is one source row of the input, i.e. one PSM with all of its
//! reporter channels. Each row is centred on the mean log2 intensity of the
//! channels it observes, so its absolute intensity cancels and only the
//! relative profile across the channels remains; a sample with several
//! channels in the row takes the mean of their centred values. A protein's
//! value in a channel is the median of those centred values over the
//! protein's rows that observe the channel. The protein's median row mean is added back so
//! the output stays on an intensity scale.

use crate::aggregation::AggregationMeasurement;
use crate::state::CellKey;
use crate::{
    HashMap, HashSet, PeptideId, ProteinId, Result, SampleId, invalid_input, median_finite,
};

/// Fewest observed samples a row needs; with one sample the centred value is
/// always zero and carries no information.
const MIN_ROW_SAMPLES: usize = 2;

#[derive(Debug, Default)]
pub(crate) struct VrefMedianAggregation {
    current: Option<FeatureRow>,
    proteins: HashMap<ProteinId, ProteinRatios>,
    /// Canonical peptides of the rows centred for each cell.
    peptides: HashMap<CellKey, HashSet<PeptideId>>,
    rows_seen: usize,
}

/// The row being read.
#[derive(Debug)]
struct FeatureRow {
    row: u64,
    protein: ProteinId,
    canonical: PeptideId,
    /// Per sample: summed log2 intensity and number of channels.
    samples: Vec<(SampleId, f64, u32)>,
    sum: f64,
    channels: u32,
}

impl FeatureRow {
    fn add(&mut self, sample: SampleId, value: f64) {
        self.sum += value;
        self.channels += 1;
        match self.samples.iter_mut().find(|(id, ..)| *id == sample) {
            Some((_, sum, count)) => {
                *sum += value;
                *count += 1;
            }
            None => self.samples.push((sample, value, 1)),
        }
    }
}

#[derive(Debug, Default)]
struct ProteinRatios {
    centred: HashMap<SampleId, Vec<f64>>,
    row_means: Vec<f64>,
}

impl VrefMedianAggregation {
    /// Add one channel of a feature row. Channels of one row arrive together,
    /// so a new `(row, protein)` closes the previous row.
    pub(crate) fn push(&mut self, measurement: AggregationMeasurement<'_>) {
        if !(measurement.intensity.is_finite() && measurement.intensity > 0.0) {
            return;
        }
        let value = measurement.intensity.log2();
        if let Some(row) = &mut self.current
            && row.row == measurement.row
            && row.protein == measurement.protein
        {
            row.add(measurement.sample, value);
            return;
        }
        self.close_row();
        let mut row = FeatureRow {
            row: measurement.row,
            protein: measurement.protein,
            canonical: measurement.canonical,
            samples: Vec::new(),
            sum: 0.0,
            channels: 0,
        };
        row.add(measurement.sample, value);
        self.current = Some(row);
    }

    fn close_row(&mut self) {
        let Some(row) = self.current.take() else {
            return;
        };
        self.rows_seen += 1;
        if row.samples.len() < MIN_ROW_SAMPLES {
            return;
        }
        // Every channel enters the row mean.
        let mean = row.sum / f64::from(row.channels);
        let ratios = self.proteins.entry(row.protein).or_default();
        for (sample, sum, count) in row.samples {
            ratios
                .centred
                .entry(sample)
                .or_default()
                .push(sum / f64::from(count) - mean);
            self.peptides
                .entry(CellKey {
                    protein: row.protein,
                    sample,
                })
                .or_default()
                .insert(row.canonical);
        }
        ratios.row_means.push(mean);
    }

    /// The canonical peptides each cell's value comes from. Rows with one
    /// sample carry no ratio, so their peptides are left out of
    /// `--min-unique` and the DEqMS peptide counts.
    pub(crate) fn take_peptides(&mut self) -> HashMap<CellKey, HashSet<PeptideId>> {
        self.close_row();
        std::mem::take(&mut self.peptides)
    }

    /// Protein values for the cells in `allowed_cells`: 2 to the power of the
    /// median centred value plus the protein's median row mean.
    pub(crate) fn finalize(
        mut self,
        allowed_cells: &HashSet<CellKey>,
    ) -> Result<HashMap<CellKey, f64>> {
        self.close_row();
        if self.rows_seen > 0 && self.proteins.is_empty() {
            return Err(invalid_input(
                "vref-median needs multiplexed feature rows (observed reporter channels of \
                 two or more samples per row); no such row was found",
            ));
        }
        let mut values = HashMap::new();
        for (protein, mut ratios) in self.proteins {
            let Some(scale) = median_finite(&mut ratios.row_means) else {
                continue;
            };
            for (sample, mut centred) in ratios.centred {
                let cell = CellKey { protein, sample };
                if !allowed_cells.contains(&cell) {
                    continue;
                }
                if let Some(ratio) = median_finite(&mut centred) {
                    values.insert(cell, (ratio + scale).exp2());
                }
            }
        }
        Ok(values)
    }
}
