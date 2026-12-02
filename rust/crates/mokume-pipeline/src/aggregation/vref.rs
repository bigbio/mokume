//! `vref-median`: protein values from the median of feature log2 ratios to a
//! per-feature virtual reference.
//!
//! A feature row is one source row of the input, i.e. one PSM with all of its
//! reporter channels. Each row is centred on the mean log2 intensity of the
//! channels it observes, so its absolute intensity cancels and only the
//! relative profile across the channels remains. A protein's value in a
//! channel is the median of those centred values over the protein's rows
//! that observe the channel. The protein's median row mean is added back so
//! the output stays on an intensity scale.

use crate::aggregation::AggregationMeasurement;
use crate::state::CellKey;
use crate::{HashMap, HashSet, ProteinId, Result, SampleId, invalid_input, median_finite};

/// Fewest observed channels a row needs; with one channel the centred value is
/// always zero and carries no information.
const MIN_ROW_CHANNELS: usize = 2;

#[derive(Debug, Default)]
pub(crate) struct VrefMedianAggregation {
    current: Option<FeatureRow>,
    proteins: HashMap<ProteinId, ProteinRatios>,
    rows_seen: usize,
}

/// The channels of the row being read: `(sample, log2 intensity)`.
#[derive(Debug)]
struct FeatureRow {
    row: u64,
    protein: ProteinId,
    channels: Vec<(SampleId, f64)>,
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
            // A sample listed twice in one row keeps its larger intensity.
            match row
                .channels
                .iter_mut()
                .find(|(sample, _)| *sample == measurement.sample)
            {
                Some((_, current)) => *current = current.max(value),
                None => row.channels.push((measurement.sample, value)),
            }
            return;
        }
        self.close_row();
        self.current = Some(FeatureRow {
            row: measurement.row,
            protein: measurement.protein,
            channels: vec![(measurement.sample, value)],
        });
    }

    fn close_row(&mut self) {
        let Some(row) = self.current.take() else {
            return;
        };
        self.rows_seen += 1;
        if row.channels.len() < MIN_ROW_CHANNELS {
            return;
        }
        let mean =
            row.channels.iter().map(|(_, value)| value).sum::<f64>() / row.channels.len() as f64;
        let ratios = self.proteins.entry(row.protein).or_default();
        for (sample, value) in row.channels {
            ratios.centred.entry(sample).or_default().push(value - mean);
        }
        ratios.row_means.push(mean);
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
                "vref-median needs multiplexed feature rows (two or more observed reporter \
                 channels per row); no such row was found",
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
