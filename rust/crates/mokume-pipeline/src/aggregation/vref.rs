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
//! Where the weights effectively hold three rows or more it is interpolated over
//! the rows around the middle of the weight; up to two the heavier row gives the
//! value.
//!
//! The mean of a row depends on which channels it observes and on nearly empty
//! ones, so each row is then shifted by its median distance to the protein's
//! values, which are taken again from the shifted rows: a median polish (Tukey,
//! Exploratory Data Analysis, 1977). Only samples that other rows observe too
//! enter the distance. The values of the polish are not interpolated: with
//! interpolated ones the shifts do not settle, and plexes without a common
//! sample move apart. The protein's weighted median row level is added back so
//! the output stays on an intensity scale.

use crate::aggregation::AggregationMeasurement;
use crate::aggregation::coisolation::{Coisolation, CoisolationBuilder};
use crate::aggregation::weights::RowWeights;
use crate::state::CellKey;
use crate::{
    HashMap, HashSet, PeptideId, ProteinId, Result, RunId, SampleId, ScanMeasures, invalid_input,
    median_finite, weighted_median,
};

/// Fewest observed samples a row needs; with one sample the centred value is
/// always zero and carries no information.
const MIN_ROW_SAMPLES: usize = 2;
/// Times the rows of a protein are shifted onto its profile at most.
const MAX_SHIFTS: usize = 10;
const TOLERANCE: f64 = 1e-9;

#[derive(Debug, Default)]
pub(crate) struct VrefMedianAggregation {
    current: Option<FeatureRow>,
    proteins: HashMap<ProteinId, ProteinRows>,
    /// Canonical peptides of the rows centred for each cell.
    peptides: HashMap<CellKey, HashSet<PeptideId>>,
    rows_seen: usize,
    /// Whether a test follows that can use the error of co-isolated peptides.
    finds_error: bool,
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

/// A row and its weight.
pub(crate) type WeightedRow<'a> = (CentredRow<'a>, f64);

/// The median of `(value, weight)` pairs, interpolated by how many values the
/// weights effectively hold, `n = (sum of weights)^2 / sum of squared weights`
/// (Kish, Survey Sampling, 1965). Up to two it is the weighted median, the value
/// of one PSM: a mean of two would let the one with more foreign signal pull a
/// changed protein towards no change. From three on it is the weighted
/// Hyndman-Fan type 7 median (Akinshin, Weighted quantile estimators, 2023,
/// arXiv:2304.07265): the mean of the values over the middle `1/n` of the
/// cumulative weight. In between the two are blended linearly. A value's pull
/// vanishes with its weight, and equal weights give the ordinary median.
pub(crate) fn interpolated_median(pairs: &mut [(f64, f64)]) -> Option<f64> {
    pairs.sort_unstable_by(|left, right| left.0.total_cmp(&right.0));
    let picked = weighted_median(pairs, &mut Vec::new())?;
    let total = pairs.iter().map(|&(_, weight)| weight).sum::<f64>();
    let squares = pairs
        .iter()
        .map(|&(_, weight)| weight * weight)
        .sum::<f64>();
    let effective = total * total / squares;
    let lower = (effective - 1.0) / (2.0 * effective);
    let upper = (effective + 1.0) / (2.0 * effective);
    let mut cumulative = 0.0;
    let mut middle = 0.0;
    for &(value, weight) in &*pairs {
        let start = cumulative / total;
        cumulative += weight;
        let covered = (cumulative / total).min(upper) - start.max(lower);
        middle += value * covered.max(0.0);
    }
    let middle = middle / (upper - lower);
    Some(picked + (effective - 2.0).clamp(0.0, 1.0) * (middle - picked))
}

/// The `median` of each sample over the shifted rows.
fn sample_medians(
    rows: &[WeightedRow<'_>],
    shifts: &[f64],
    mut median: impl FnMut(&mut [(f64, f64)]) -> Option<f64>,
) -> HashMap<SampleId, f64> {
    let mut centred = HashMap::<SampleId, Vec<(f64, f64)>>::new();
    for ((row, weight), shift) in rows.iter().zip(shifts) {
        for (sample, value) in row.samples.iter().zip(row.centred) {
            centred
                .entry(*sample)
                .or_default()
                .push((value - shift, *weight));
        }
    }
    centred
        .into_iter()
        .filter_map(|(sample, mut values)| Some((sample, median(&mut values)?)))
        .collect()
}

/// Samples that at least two rows observe. In the others a row is the protein's
/// value itself, so its distance is zero whatever its offset is.
fn shared_samples(rows: &[WeightedRow<'_>]) -> HashSet<SampleId> {
    let mut seen = HashSet::new();
    rows.iter()
        .flat_map(|(row, _)| row.samples)
        .filter(|sample| !seen.insert(**sample))
        .copied()
        .collect()
}

/// The log2 value of each sample of a protein. A row that shares no sample with
/// another keeps its mean.
pub(crate) fn protein_profile(rows: &[WeightedRow<'_>]) -> Option<HashMap<SampleId, f64>> {
    let shared = shared_samples(rows);
    let mut shifts = vec![0.0; rows.len()];
    let mut scratch = Vec::new();
    let mut picked = |values: &mut [(f64, f64)]| weighted_median(values, &mut scratch);
    let mut polished = sample_medians(rows, &shifts, &mut picked);
    for _ in 0..MAX_SHIFTS {
        let mut settled = true;
        for ((row, _), shift) in rows.iter().zip(&mut shifts) {
            let mut distances = row
                .samples
                .iter()
                .zip(row.centred)
                .filter(|(sample, _)| shared.contains(sample))
                .filter_map(|(sample, value)| Some(value - polished.get(sample)?))
                .collect::<Vec<_>>();
            let distance = median_finite(&mut distances).unwrap_or(0.0);
            settled &= (distance - *shift).abs() < TOLERANCE;
            *shift = distance;
        }
        if settled {
            break;
        }
        polished = sample_medians(rows, &shifts, &mut picked);
    }
    let mut profile = sample_medians(rows, &shifts, interpolated_median);
    let mut levels = rows
        .iter()
        .zip(&shifts)
        .map(|((row, weight), shift)| (row.mean + shift, *weight))
        .collect::<Vec<_>>();
    let level = interpolated_median(&mut levels)?;
    profile.values_mut().for_each(|value| *value += level);
    Some(profile)
}

impl VrefMedianAggregation {
    pub(crate) fn new(finds_error: bool) -> Self {
        Self {
            finds_error,
            ..Self::default()
        }
    }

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

    /// Protein values for the cells in `allowed_cells`, and the error that
    /// co-isolated peptides leave in them when a test follows and the weights
    /// find any.
    pub(crate) fn finalize(
        mut self,
        allowed_cells: &HashSet<CellKey>,
    ) -> Result<(HashMap<CellKey, f64>, Option<Coisolation>)> {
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
        let mut errors = (self.finds_error && weights.find_added_signal())
            .then(|| CoisolationBuilder::new(&proteins));
        let mut values = HashMap::new();
        for (protein, rows) in proteins {
            let rows = rows
                .iter()
                .map(|row| {
                    let weight = weights.weight(&row);
                    (row, weight)
                })
                .collect::<Vec<_>>();
            let profile = protein_profile(&rows).unwrap_or_default();
            if let Some(errors) = &mut errors {
                errors.add(protein, &rows, &profile);
            }
            for (sample, value) in profile {
                let cell = CellKey { protein, sample };
                if allowed_cells.contains(&cell) {
                    values.insert(cell, value.exp2());
                }
            }
        }
        Ok((values, errors.map(CoisolationBuilder::finish)))
    }
}
