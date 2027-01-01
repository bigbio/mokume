//! Weights of the feature rows of `vref-median`, learned from the rows.
//!
//! Peptides isolated together with the identified one add the mean channel
//! profile of their plex to its reporter ions, which pulls the ratios of the row
//! towards 1. The added share E of a row is modelled as a non-negative
//! combination of the measures that the search engine reports for its isolation
//! window, `E = a * interference + c * (1 - purity)`, and the row weighs
//! `(1 - E)^2`.
//!
//! The rows of one protein in one plex should show one profile, so what a row
//! deviates from the weighted mean of the protein's other rows, towards the plex
//! mean, tells how much of it is added: `a` and `c` are the least squares fit of
//! that deviation over all proteins, repeated with the weights it gives until it
//! settles. Only rows that observe every sample of their plex take part: a row
//! that misses one shares its signal among the others, which would read as a
//! deviation. No quantity known from the experimental design is used.

use crate::aggregation::vref::{CentredRow, ProteinRows};
use crate::{
    BTreeMap, BTreeSet, HashMap, IntoParallelRefIterator, ParallelIterator, ProteinId, RunId,
    SampleId, ScanMeasures, info, median_finite, warn,
};

/// Largest added share, so that every row keeps some weight.
const MAX_SHARE: f64 = 0.95;
/// Least weight of a protein's other rows that gives a profile to compare with.
const MIN_REFERENCE_WEIGHT: f64 = 1e-3;
const MAX_ROUNDS: usize = 30;
const TOLERANCE: f64 = 1e-4;

/// Interference and impurity (1 - purity) of a row, or their coefficients.
type Terms = [f64; 2];

#[derive(Debug)]
pub(crate) struct RowWeights {
    pub(crate) coefficients: Terms,
    /// Taken by a row without a measure: the median of the rows that have it.
    typical: Terms,
}

impl RowWeights {
    /// Learn the weights from the rows of all proteins. Without any measure
    /// every row weighs 1.
    pub(crate) fn learn(proteins: &[(ProteinId, ProteinRows)]) -> Self {
        let mut weights = Self::start(proteins);
        if weights.coefficients == [0.0, 0.0] {
            return weights;
        }
        let plexes = Plexes::new(proteins);
        let rounds = (1..=MAX_ROUNDS).find(|_| {
            let parts = proteins
                .par_iter()
                .map(|(_, rows)| weights.fit(rows, &plexes))
                .collect::<Vec<_>>();
            let next = parts
                .iter()
                .fold(LeastSquares::default(), LeastSquares::add)
                .solve();
            let settled = weights
                .coefficients
                .iter()
                .zip(next)
                .all(|(old, new)| (old - new).abs() < TOLERANCE);
            weights.coefficients = next;
            settled
        });
        let [interference, impurity] = weights.coefficients;
        let message = "vref-median weighs a PSM by (1 - share)^2, share = interference and impurity (1 - precursor purity) times these learned coefficients";
        match rounds {
            Some(rounds) => info!(interference, impurity, rounds, "{message}"),
            None => warn!(
                interference,
                impurity, "{message}, which still changed after {MAX_ROUNDS} rounds"
            ),
        }
        weights
    }

    /// The weights before the first fit: the measures that the rows have explain
    /// the added share in equal parts, and a row without a measure takes the
    /// median of the rows that have it.
    fn start(proteins: &[(ProteinId, ProteinRows)]) -> Self {
        let rows = || proteins.iter().flat_map(|(_, rows)| rows.iter());
        let mut measured: [Vec<f64>; 2] = [
            rows().filter_map(|row| row.measures.interference).collect(),
            rows()
                .filter_map(|row| row.measures.purity.map(impurity))
                .collect(),
        ];
        let part = if measured.iter().all(|values| !values.is_empty()) {
            0.5
        } else {
            1.0
        };
        Self {
            coefficients: measured
                .each_ref()
                .map(|values| if values.is_empty() { 0.0 } else { part }),
            typical: measured
                .each_mut()
                .map(|values| median_finite(values).unwrap_or(0.0)),
        }
    }

    pub(crate) fn weight(&self, measures: ScanMeasures) -> f64 {
        weight_of(&self.terms(measures), &self.coefficients)
    }

    fn terms(&self, measures: ScanMeasures) -> Terms {
        [
            measures.interference.unwrap_or(self.typical[0]),
            measures.purity.map_or(self.typical[1], impurity),
        ]
    }

    fn fit(&self, rows: &ProteinRows, plexes: &Plexes) -> LeastSquares {
        let mut by_plex = BTreeMap::<usize, Vec<Profile>>::new();
        for row in rows.iter() {
            let plex = plexes.by_run[&row.run];
            let Some(shares) = plexes.profile(plex, &row) else {
                continue;
            };
            let terms = self.terms(row.measures);
            by_plex.entry(plex).or_default().push(Profile {
                weight: weight_of(&terms, &self.coefficients),
                terms,
                shares,
            });
        }
        let mut sums = LeastSquares::default();
        for (plex, profiles) in by_plex {
            sums.observe(&profiles, &plexes.means[plex], &self.coefficients);
        }
        sums
    }
}

fn impurity(purity: f64) -> f64 {
    (1.0 - purity).clamp(0.0, 1.0)
}

fn share_of(terms: &Terms, coefficients: &Terms) -> f64 {
    (terms[0] * coefficients[0] + terms[1] * coefficients[1]).clamp(0.0, MAX_SHARE)
}

fn weight_of(terms: &Terms, coefficients: &Terms) -> f64 {
    (1.0 - share_of(terms, coefficients)).powi(2)
}

/// One row's channel intensities as shares of their sum.
struct Profile {
    weight: f64,
    terms: Terms,
    shares: Vec<f64>,
}

/// The runs that measure the same samples, and the mean profile of their rows
/// that observe every sample.
struct Plexes {
    by_run: HashMap<RunId, usize>,
    samples: Vec<Vec<SampleId>>,
    means: Vec<Vec<f64>>,
}

impl Plexes {
    fn new(proteins: &[(ProteinId, ProteinRows)]) -> Self {
        let rows = || proteins.iter().flat_map(|(_, rows)| rows.iter());
        let mut runs = BTreeMap::<RunId, BTreeSet<SampleId>>::new();
        for row in rows() {
            runs.entry(row.run).or_default().extend(row.samples);
        }
        let mut indices = BTreeMap::<Vec<SampleId>, usize>::new();
        let mut samples = Vec::new();
        let mut by_run = HashMap::new();
        for (run, measured) in runs {
            let measured = measured.into_iter().collect::<Vec<_>>();
            let index = *indices.entry(measured).or_insert_with_key(|measured| {
                samples.push(measured.clone());
                samples.len() - 1
            });
            by_run.insert(run, index);
        }
        let means = samples.iter().map(|samples| vec![0.0; samples.len()]);
        let mut plexes = Self {
            means: means.collect(),
            by_run,
            samples,
        };
        let mut counts = vec![0.0; plexes.samples.len()];
        for row in rows() {
            let plex = plexes.by_run[&row.run];
            if let Some(profile) = plexes.profile(plex, &row) {
                add_scaled(&mut plexes.means[plex], &profile, 1.0);
                counts[plex] += 1.0;
            }
        }
        for (mean, count) in plexes.means.iter_mut().zip(counts) {
            mean.iter_mut().for_each(|share| *share /= count);
        }
        plexes
    }

    /// A row's profile, `None` when it misses a sample of its plex.
    fn profile(&self, plex: usize, row: &CentredRow<'_>) -> Option<Vec<f64>> {
        let samples = &self.samples[plex];
        if row.samples.len() < samples.len() {
            return None;
        }
        let mut shares = vec![0.0; samples.len()];
        for (sample, centred) in row.samples.iter().zip(row.centred) {
            if let Ok(index) = samples.binary_search(sample) {
                shares[index] = centred.exp2();
            }
        }
        let total = shares.iter().sum::<f64>();
        shares.iter_mut().for_each(|share| *share /= total);
        Some(shares)
    }
}

fn add_scaled(sums: &mut [f64], values: &[f64], scale: f64) {
    for (sum, value) in sums.iter_mut().zip(values) {
        *sum += scale * value;
    }
}

/// Normal equations of the deviations on the two terms.
#[derive(Debug, Default, Clone, Copy)]
struct LeastSquares {
    squares: Terms,
    cross: f64,
    right: Terms,
}

impl LeastSquares {
    /// Add the rows of one protein in one plex, each compared with the
    /// weighted mean of the others.
    fn observe(&mut self, profiles: &[Profile], mean: &[f64], coefficients: &Terms) {
        if profiles.len() < 2 {
            return;
        }
        let mut weight = 0.0;
        let mut terms = Terms::default();
        let mut shares = vec![0.0; mean.len()];
        for profile in profiles {
            weight += profile.weight;
            add_scaled(&mut terms, &profile.terms, profile.weight);
            add_scaled(&mut shares, &profile.shares, profile.weight);
        }
        for profile in profiles {
            let others = weight - profile.weight;
            if others <= MIN_REFERENCE_WEIGHT {
                continue;
            }
            let reference = |sum: f64, value: f64| (sum - profile.weight * value) / others;
            let reference_terms = [0, 1].map(|term| reference(terms[term], profile.terms[term]));
            let own = 1.0 - share_of(&reference_terms, coefficients);
            let mut pull = 0.0;
            let mut deviation = 0.0;
            for ((sum, share), mean) in shares.iter().zip(&profile.shares).zip(mean) {
                let expected = reference(*sum, *share);
                let towards_mean = (mean - expected) / own;
                pull += towards_mean * towards_mean;
                deviation += towards_mean * (share - expected);
            }
            let confidence = others / (others + 1.0);
            let excess = [0, 1].map(|term| profile.terms[term] - reference_terms[term]);
            for term in [0, 1] {
                self.squares[term] += confidence * pull * excess[term] * excess[term];
                self.right[term] += confidence * deviation * excess[term];
            }
            self.cross += confidence * pull * excess[0] * excess[1];
        }
    }

    fn add(self, other: &Self) -> Self {
        Self {
            squares: [0, 1].map(|term| self.squares[term] + other.squares[term]),
            cross: self.cross + other.cross,
            right: [0, 1].map(|term| self.right[term] + other.right[term]),
        }
    }

    /// The non-negative coefficients with the least squared error: those of
    /// both terms, or of the one term that explains more on its own.
    fn solve(&self) -> Terms {
        let [first, second] = self.squares;
        let determinant = first * second - self.cross * self.cross;
        if determinant > f64::EPSILON * first * second {
            let both = [
                (self.right[0] * second - self.right[1] * self.cross) / determinant,
                (self.right[1] * first - self.right[0] * self.cross) / determinant,
            ];
            if both.iter().all(|coefficient| *coefficient >= 0.0) {
                return both;
            }
        }
        let alone = [0, 1].map(|term| {
            if self.squares[term] > 0.0 {
                (self.right[term] / self.squares[term]).max(0.0)
            } else {
                0.0
            }
        });
        if alone[0] * self.right[0] >= alone[1] * self.right[1] {
            [alone[0], 0.0]
        } else {
            [0.0, alone[1]]
        }
    }
}
