//! `vref-median`: protein values from the median of feature log2 ratios to a
//! per-feature virtual reference.
//!
//! A feature row is one source row of the input, i.e. one PSM with all of its
//! reporter channels. Each row is centred on the mean log2 intensity of the
//! channels it observes, so its absolute intensity cancels and only the
//! relative profile across the channels remains; a sample with several
//! channels in the row takes the mean of their centred values. A protein's
//! profile is taken from those centred values with the weights of [`RowWeights`],
//! in two parts. Its shape is the [`shared_median`] of each channel over the rows
//! that observe it. Peptides isolated together with the identified one shrink the
//! profile of a row and mostly keep its shape, so the size comes from the cleaner
//! rows: it is the [`interpolated_median`] of the slopes of the rows on the shape.
//! The plexes of a protein share one size, because the difference between theirs
//! is mostly noise. Rows of equal weight, as in a file without scan measures, keep
//! the size of their shape.
//!
//! The mean of a row depends on which channels it observes and on nearly empty
//! ones, so each row is then shifted by its median distance to the protein's
//! values, which are taken again from the shifted rows: a median polish (Tukey,
//! Exploratory Data Analysis, 1977). Only samples that other rows observe too
//! enter the distance. The values of the polish are picked, not interpolated: with
//! interpolated ones the shifts do not settle, and plexes without a common
//! sample move apart. The protein's weighted median row level is added back so
//! the output stays on an intensity scale.

use crate::aggregation::AggregationMeasurement;
use crate::aggregation::coisolation::{Coisolation, CoisolationBuilder};
use crate::aggregation::weights::{Plexes, RowWeights};
use crate::state::CellKey;
use crate::{
    BTreeMap, BTreeSet, HashMap, HashSet, PeptideId, ProteinId, Result, RunId, SampleId,
    ScanMeasures, invalid_input, median_finite, weighted_median,
};
use std::cmp::Reverse;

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

/// A row, its weight and the distance it is shifted by.
pub(crate) struct WeightedRow<'a> {
    pub(crate) row: CentredRow<'a>,
    pub(crate) weight: f64,
    shift: f64,
}

impl<'a> WeightedRow<'a> {
    pub(crate) fn new(row: CentredRow<'a>, weight: f64) -> Self {
        Self {
            row,
            weight,
            shift: 0.0,
        }
    }

    fn values(&self) -> impl Iterator<Item = (SampleId, f64)> + '_ {
        let samples = self.row.samples.iter().copied();
        samples.zip(self.row.centred.iter().map(|value| value - self.shift))
    }
}

/// How many values the weights of `(value, weight)` pairs effectively hold,
/// `(sum of weights)^2 / sum of squared weights` (Kish, Survey Sampling, 1965).
fn effective_count(pairs: &[(f64, f64)]) -> f64 {
    let total = pairs.iter().map(|&(_, weight)| weight).sum::<f64>();
    let squares = pairs.iter().map(|&(_, weight)| weight * weight);
    total * total / squares.sum::<f64>()
}

/// The weighted Hyndman-Fan type 7 median of `(value, weight)` pairs (Akinshin,
/// Weighted quantile estimators, 2023, arXiv:2304.07265): the mean of the values
/// over the middle `1/n` of the cumulative weight, with `n` the
/// [`effective_count`].
fn type7_median(pairs: &mut [(f64, f64)]) -> Option<f64> {
    if pairs.is_empty() {
        return None;
    }
    pairs.sort_unstable_by(|left, right| left.0.total_cmp(&right.0));
    let total = pairs.iter().map(|&(_, weight)| weight).sum::<f64>();
    let effective = effective_count(pairs);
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
    Some(middle / (upper - lower))
}

/// `few` where the weights of the pairs effectively hold up to two values, their
/// [`type7_median`] from three on, and a linear blend of the two in between. A
/// value's pull vanishes with its weight.
fn blended_median(pairs: &mut [(f64, f64)], few: f64) -> Option<f64> {
    let middle = type7_median(pairs)?;
    let share = (effective_count(pairs) - 2.0).clamp(0.0, 1.0);
    Some(few + share * (middle - few))
}

/// The [`blended_median`] with the weighted median, the value of one PSM, for few
/// values: a mean of two would let the one with more foreign signal pull a changed
/// protein towards no change. Equal weights give the ordinary median.
pub(crate) fn interpolated_median(pairs: &mut [(f64, f64)]) -> Option<f64> {
    let picked = weighted_median(pairs, &mut Vec::new())?;
    blended_median(pairs, picked)
}

/// The [`blended_median`] with the weighted mean for few values, for the shape of a
/// profile, to which every PSM adds.
fn shared_median(pairs: &mut [(f64, f64)]) -> Option<f64> {
    let (sum, total) = pairs.iter().fold((0.0, 0.0), |(sum, total), pair| {
        (sum + pair.0 * pair.1, total + pair.1)
    });
    blended_median(pairs, sum / total)
}

/// The `median` of each sample over the shifted rows.
fn sample_medians<'a>(
    rows: impl IntoIterator<Item = &'a WeightedRow<'a>>,
    mut median: impl FnMut(&mut [(f64, f64)]) -> Option<f64>,
) -> BTreeMap<SampleId, f64> {
    let mut centred = BTreeMap::<SampleId, Vec<(f64, f64)>>::new();
    for row in rows {
        for (sample, value) in row.values() {
            centred.entry(sample).or_default().push((value, row.weight));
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
        .flat_map(|row| row.row.samples)
        .filter(|sample| !seen.insert(**sample))
        .copied()
        .collect()
}

/// Shift each row by its median distance to the values of the protein. A row
/// that shares no sample with another keeps its mean.
fn align(rows: &mut [WeightedRow<'_>]) {
    let shared = shared_samples(rows);
    let mut scratch = Vec::new();
    for _ in 0..MAX_SHIFTS {
        let picked = sample_medians(&*rows, |values| weighted_median(values, &mut scratch));
        let mut settled = true;
        for row in &mut *rows {
            let samples = row.row.samples.iter().zip(row.row.centred);
            let mut distances = samples
                .filter(|(sample, _)| shared.contains(sample))
                .filter_map(|(sample, value)| Some(value - picked.get(sample)?))
                .collect::<Vec<_>>();
            let distance = median_finite(&mut distances).unwrap_or(0.0);
            settled &= (distance - row.shift).abs() < TOLERANCE;
            row.shift = distance;
        }
        if settled {
            break;
        }
    }
}

fn mean(values: impl ExactSizeIterator<Item = f64>) -> f64 {
    let count = values.len() as f64;
    values.sum::<f64>() / count
}

/// The slope of a row on `shape` and the squares of the shape that it observes.
fn slope(row: &WeightedRow<'_>, shape: &BTreeMap<SampleId, f64>) -> (f64, f64) {
    let pairs = row
        .values()
        .filter_map(|(sample, value)| Some((*shape.get(&sample)?, value)))
        .collect::<Vec<_>>();
    let centre = mean(pairs.iter().map(|pair| pair.0));
    let level = mean(pairs.iter().map(|pair| pair.1));
    let (products, squares) = pairs.iter().fold((0.0, 0.0), |(products, squares), pair| {
        let distance = pair.0 - centre;
        (
            products + distance * (pair.1 - level),
            squares + distance * distance,
        )
    });
    (products / squares, squares)
}

/// The size that the clean rows give the shape, one for all plexes of the protein.
/// A row that misses channels counts by the part of the shape that it observes. Of
/// rows with equal weights none is cleaner, so the shape keeps its size.
fn size(rows: &[WeightedRow<'_>], shape: &BTreeMap<SampleId, f64>) -> f64 {
    if rows.iter().all(|row| row.weight == rows[0].weight) {
        return 1.0;
    }
    let mut slopes = rows
        .iter()
        .map(|row| (slope(row, shape), row.weight))
        .filter(|((_, squares), _)| *squares > 0.0)
        .map(|((slope, squares), weight)| (slope, squares * weight))
        .collect::<Vec<_>>();
    interpolated_median(&mut slopes).unwrap_or(1.0)
}

/// The samples of a protein in each of its plexes and the weight of its rows there.
/// A plex whose samples are all in another, as a run that misses a channel, belongs
/// to that one.
fn samples_by_plex(rows: &[WeightedRow<'_>], plexes: &Plexes) -> Vec<(BTreeSet<SampleId>, f64)> {
    let mut by_plex = BTreeMap::<usize, (BTreeSet<SampleId>, f64)>::new();
    for row in rows {
        let (samples, weight) = by_plex.entry(plexes.whole_of(row.row.run)).or_default();
        samples.extend(row.row.samples);
        *weight += row.weight;
    }
    let mut by_size = by_plex.into_values().collect::<Vec<_>>();
    by_size.sort_by_key(|(samples, _)| Reverse(samples.len()));
    let mut joined = Vec::<(BTreeSet<SampleId>, f64)>::new();
    for (samples, weight) in by_size {
        match joined
            .iter_mut()
            .find(|(larger, _)| samples.is_subset(larger))
        {
            Some((_, total)) => *total += weight,
            None => joined.push((samples, weight)),
        }
    }
    joined
}

/// The log2 value of each sample of a protein: the shape, which each plex takes to
/// the size of the protein about the mean of its samples. A sample of several
/// plexes takes the median over them.
pub(crate) fn protein_profile(
    rows: &mut [WeightedRow<'_>],
    plexes: &Plexes,
) -> Option<BTreeMap<SampleId, f64>> {
    align(rows);
    let shape = sample_medians(&*rows, shared_median);
    let size = size(rows, &shape);
    let mut values = BTreeMap::<SampleId, Vec<(f64, f64)>>::new();
    for (samples, weight) in samples_by_plex(rows, plexes) {
        let centre = mean(samples.iter().map(|sample| shape[sample]));
        for sample in samples {
            let value = centre + (shape[&sample] - centre) * size;
            values.entry(sample).or_default().push((value, weight));
        }
    }
    let mut levels = rows
        .iter()
        .map(|row| (row.row.mean + row.shift, row.weight))
        .collect::<Vec<_>>();
    let level = interpolated_median(&mut levels)?;
    values
        .into_iter()
        .map(|(sample, mut values)| Some((sample, interpolated_median(&mut values)? + level)))
        .collect()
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
        let plexes = Plexes::new(&proteins);
        let weights = RowWeights::learn(&proteins, &plexes);
        let mut errors = (self.finds_error && weights.find_added_signal())
            .then(|| CoisolationBuilder::new(&plexes));
        let mut values = HashMap::new();
        for (protein, rows) in proteins {
            let mut rows = rows
                .iter()
                .map(|row| {
                    let weight = weights.weight(&row);
                    WeightedRow::new(row, weight)
                })
                .collect::<Vec<_>>();
            let profile = protein_profile(&mut rows, &plexes).unwrap_or_default();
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
