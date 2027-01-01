//! `vref-median`: protein values from the median of feature log2 ratios to a
//! per-feature virtual reference.
//!
//! A feature row is one source row of the input, i.e. one PSM with all of its
//! reporter channels. Each row is centred on the mean log2 intensity of the
//! channels it observes, so its absolute intensity cancels and only the
//! relative profile across the channels remains; a sample with several
//! channels in the row takes the mean of their centred values. A protein's
//! value in a channel is the weighted median of those centred values over the
//! protein's rows that observe the channel, with the weights of [`RowWeights`].
//! The protein's weighted median row mean is added back so the output stays on
//! an intensity scale.

use crate::aggregation::AggregationMeasurement;
use crate::aggregation::weights::RowWeights;
use crate::state::CellKey;
use crate::{
    HashMap, HashSet, PeptideId, ProteinId, Result, RunId, SampleId, ScanMeasures, invalid_input,
    weighted_median,
};

/// Fewest observed samples a row needs; with one sample the centred value is
/// always zero and carries no information.
const MIN_ROW_SAMPLES: usize = 2;

#[derive(Debug, Default)]
pub(crate) struct VrefMedianAggregation {
    current: Option<FeatureRow>,
    proteins: HashMap<ProteinId, ProteinRows>,
    /// Canonical peptides of the rows centred for each cell.
    peptides: HashMap<CellKey, HashSet<PeptideId>>,
    rows_seen: usize,
}

/// The row being read.
#[derive(Debug)]
struct FeatureRow {
    row: u64,
    run: RunId,
    measures: ScanMeasures,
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

/// The centred rows of one protein; the samples and values of all rows lie end
/// to end.
#[derive(Debug, Default)]
pub(crate) struct ProteinRows {
    rows: Vec<RowEnd>,
    samples: Vec<SampleId>,
    centred: Vec<f64>,
}

#[derive(Debug)]
struct RowEnd {
    end: usize,
    run: RunId,
    measures: ScanMeasures,
    mean: f64,
}

pub(crate) struct CentredRow<'a> {
    pub(crate) run: RunId,
    pub(crate) measures: ScanMeasures,
    /// Mean log2 intensity of the row's channels.
    mean: f64,
    pub(crate) samples: &'a [SampleId],
    pub(crate) centred: &'a [f64],
}

impl ProteinRows {
    /// Add a row with its mean log2 intensity and the centred value of each
    /// sample it observes.
    pub(crate) fn push(
        &mut self,
        run: RunId,
        measures: ScanMeasures,
        mean: f64,
        channels: impl IntoIterator<Item = (SampleId, f64)>,
    ) {
        for (sample, centred) in channels {
            self.samples.push(sample);
            self.centred.push(centred);
        }
        self.rows.push(RowEnd {
            end: self.samples.len(),
            run,
            measures,
            mean,
        });
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = CentredRow<'_>> {
        let mut start = 0;
        self.rows.iter().map(move |row| {
            let channels = start..row.end;
            start = row.end;
            CentredRow {
                run: row.run,
                measures: row.measures,
                mean: row.mean,
                samples: &self.samples[channels.clone()],
                centred: &self.centred[channels],
            }
        })
    }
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
            run: measurement.run,
            measures: measurement.measures,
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
        self.proteins.entry(row.protein).or_default().push(
            row.run,
            row.measures,
            mean,
            row.samples
                .iter()
                .map(|(sample, sum, count)| (*sample, sum / f64::from(*count) - mean)),
        );
        for (sample, ..) in row.samples {
            self.peptides
                .entry(CellKey {
                    protein: row.protein,
                    sample,
                })
                .or_default()
                .insert(row.canonical);
        }
    }

    /// The canonical peptides each cell's value comes from. Rows with one
    /// sample carry no ratio, so their peptides are left out of
    /// `--min-unique` and the DEqMS peptide counts.
    pub(crate) fn take_peptides(&mut self) -> HashMap<CellKey, HashSet<PeptideId>> {
        self.close_row();
        std::mem::take(&mut self.peptides)
    }

    /// Protein values for the cells in `allowed_cells`: 2 to the power of the
    /// weighted median centred value plus that of the protein's row means.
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
        let mut proteins = self.proteins.into_iter().collect::<Vec<_>>();
        proteins.sort_unstable_by_key(|(protein, _)| *protein);
        let weights = RowWeights::learn(&proteins);
        let mut values = HashMap::new();
        let mut scratch = Vec::new();
        for (protein, rows) in proteins {
            let mut means = Vec::with_capacity(rows.rows.len());
            let mut ratios = HashMap::<SampleId, Vec<(f64, f64)>>::new();
            for row in rows.iter() {
                let weight = weights.weight(row.measures);
                means.push((row.mean, weight));
                for (sample, centred) in row.samples.iter().zip(row.centred) {
                    ratios.entry(*sample).or_default().push((*centred, weight));
                }
            }
            let Some(scale) = weighted_median(&mut means, &mut scratch) else {
                continue;
            };
            for (sample, mut centred) in ratios {
                let cell = CellKey { protein, sample };
                if !allowed_cells.contains(&cell) {
                    continue;
                }
                if let Some(ratio) = weighted_median(&mut centred, &mut scratch) {
                    values.insert(cell, (ratio + scale).exp2());
                }
            }
        }
        Ok(values)
    }
}
