//! Weights of the feature rows of `vref-median`, learned from the rows.
//!
//! Peptides isolated together with the identified one add the mean channel
//! profile of their plex to its reporter ions, which pulls the ratios of the row
//! towards 1. The added share E of a row is modelled as a non-negative
//! combination of the measures that the search engine reports for it,
//! `E = a * interference + c * (1 - purity) + u * unexplained`, and the row
//! weighs `(1 - E)^2`. How much of an MS2 scan a peptide explains depends on the
//! instrument, so `unexplained` is 1 minus the percentile rank of the row's
//! explained ion current among the rows of its run.
//!
//! The rows of one protein in one plex should show one profile, so what a row
//! deviates from the weighted mean of the protein's other rows, towards the plex
//! mean, tells how much of it is added: the coefficients are the least squares fit of
//! that deviation over all proteins, repeated with the weights it gives until it
//! settles. Only rows that observe every sample of their plex take part: a row
//! that misses one shares its signal among the others, which would read as a
//! deviation. No quantity known from the experimental design is used.

use crate::aggregation::vref::{CentredRow, ProteinRows};
use crate::{
    BTreeMap, BTreeSet, HashMap, IntoParallelRefIterator, ParallelIterator, ProteinId, RunId,
    SampleId, info, median_finite, warn,
};
use std::cmp::Reverse;

/// Largest added share, so that every row keeps some weight.
const MAX_SHARE: f64 = 0.95;
/// Least weight of a protein's other rows that gives a profile to compare with.
const MIN_REFERENCE_WEIGHT: f64 = 1e-3;
const MAX_ROUNDS: usize = 30;
const TOLERANCE: f64 = 1e-4;
/// Part of a term's squares that must be variation the other terms leave.
const SINGULAR: f64 = 1e-12;

const TERMS: usize = 3;

/// Interference, impurity (1 - purity) and unexplained rank of a row, or their
/// coefficients.
type Terms = [f64; TERMS];

#[derive(Debug)]
pub(crate) struct RowWeights {
    pub(crate) coefficients: Terms,
    /// Taken by a row without interference or purity: the median of the rows
    /// that have it.
    typical: [f64; 2],
    /// Explained ion currents of each run, sorted.
    explained: HashMap<RunId, Vec<f64>>,
}

impl RowWeights {
    /// Learn the weights from the rows of all proteins. Without any measure
    /// every row weighs 1.
    pub(crate) fn learn(proteins: &[(ProteinId, ProteinRows)]) -> Self {
        let mut weights = Self::start(proteins);
        if weights.coefficients == Terms::default() {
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
        let [interference, impurity, unexplained] = weights.coefficients;
        let message = "vref-median weighs a PSM by (1 - share)^2, share = interference, impurity (1 - precursor purity) and unexplained rank of the MS2 signal times these learned coefficients";
        match rounds {
            Some(rounds) => info!(interference, impurity, unexplained, rounds, "{message}"),
            None => warn!(
                interference,
                impurity, unexplained, "{message}, which still changed after {MAX_ROUNDS} rounds"
            ),
        }
        weights
    }

    /// The weights before the first fit: the measures that the rows have explain
    /// the added share in equal parts, and a row without a measure takes the
    /// median of the rows that have it.
    fn start(proteins: &[(ProteinId, ProteinRows)]) -> Self {
        let rows = || proteins.iter().flat_map(|(_, rows)| rows.iter());
        let mut interference: Vec<f64> =
            rows().filter_map(|row| row.measures.interference).collect();
        let mut impure: Vec<f64> = rows()
            .filter_map(|row| row.measures.purity.map(impurity))
            .collect();
        let mut explained = HashMap::<RunId, Vec<f64>>::new();
        for row in rows() {
            if let Some(value) = row.measures.explained {
                explained.entry(row.run).or_default().push(value);
            }
        }
        for values in explained.values_mut() {
            values.sort_unstable_by(f64::total_cmp);
        }
        let measured = [
            interference.is_empty(),
            impure.is_empty(),
            explained.is_empty(),
        ]
        .map(|missing| if missing { 0.0 } else { 1.0 });
        let parts = measured.iter().sum::<f64>().max(1.0);
        Self {
            coefficients: measured.map(|part| part / parts),
            typical: [&mut interference, &mut impure]
                .map(|values| median_finite(values).unwrap_or(0.0)),
            explained,
        }
    }

    /// Whether the measures explain any of the rows' deviations.
    pub(crate) fn find_added_signal(&self) -> bool {
        self.coefficients != Terms::default()
    }

    pub(crate) fn weight(&self, row: &CentredRow<'_>) -> f64 {
        weight_of(&self.terms(row), &self.coefficients)
    }

    fn terms(&self, row: &CentredRow<'_>) -> Terms {
        let measures = row.measures;
        [
            measures.interference.unwrap_or(self.typical[0]),
            measures.purity.map_or(self.typical[1], impurity),
            self.unexplained(row.run, measures.explained),
        ]
    }

    /// 1 minus the percentile rank of `value` in its run; equal values share the
    /// middle of their ranks, and a row without a value takes the middle one.
    fn unexplained(&self, run: RunId, value: Option<f64>) -> f64 {
        let (Some(run), Some(value)) = (self.explained.get(&run), value) else {
            return 0.5;
        };
        let below = run.partition_point(|other| *other < value);
        let up_to = run.partition_point(|other| *other <= value);
        1.0 - (below + up_to) as f64 / (2 * run.len()) as f64
    }

    fn fit(&self, rows: &ProteinRows, plexes: &Plexes) -> LeastSquares {
        let mut by_plex = BTreeMap::<usize, Vec<Profile>>::new();
        for row in rows.iter() {
            let plex = plexes.by_run[&row.run];
            let Some(shares) = plexes.profile(plex, &row) else {
                continue;
            };
            let terms = self.terms(&row);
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

fn dot(left: &Terms, right: &Terms) -> f64 {
    left.iter().zip(right).map(|(a, b)| a * b).sum()
}

fn impurity(purity: f64) -> f64 {
    (1.0 - purity).clamp(0.0, 1.0)
}

fn share_of(terms: &Terms, coefficients: &Terms) -> f64 {
    dot(terms, coefficients).clamp(0.0, MAX_SHARE)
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
pub(super) struct Plexes {
    by_run: HashMap<RunId, usize>,
    pub(super) samples: Vec<Vec<SampleId>>,
    pub(super) means: Vec<Vec<f64>>,
    /// For each plex the largest one that has all its samples.
    wholes: Vec<usize>,
}

impl Plexes {
    pub(super) fn new(proteins: &[(ProteinId, ProteinRows)]) -> Self {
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
            wholes: wholes(&samples),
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

    /// The plex that a run measures. The fit keeps a run in which no row shows
    /// some channel apart, since its rows still compare with each other, but it
    /// belongs to the plex that has this channel.
    pub(super) fn whole_of(&self, run: RunId) -> usize {
        self.wholes[self.by_run[&run]]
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

fn wholes(samples: &[Vec<SampleId>]) -> Vec<usize> {
    let sets = samples
        .iter()
        .map(|samples| samples.iter().collect::<BTreeSet<_>>())
        .collect::<Vec<_>>();
    sets.iter()
        .map(|own| {
            (0..sets.len())
                .filter(|plex| own.is_subset(&sets[*plex]))
                .max_by_key(|plex| (sets[*plex].len(), Reverse(*plex)))
                .unwrap_or_default()
        })
        .collect()
}

fn add_scaled(sums: &mut [f64], values: &[f64], scale: f64) {
    for (sum, value) in sums.iter_mut().zip(values) {
        *sum += scale * value;
    }
}

/// Normal equations of the deviations on the terms.
#[derive(Debug, Default, Clone, Copy)]
struct LeastSquares {
    squares: [Terms; TERMS],
    right: Terms,
    /// Squares of the terms themselves, against which their variation is measured.
    scale: Terms,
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
            let reference_terms: Terms =
                std::array::from_fn(|term| reference(terms[term], profile.terms[term]));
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
            let excess: Terms =
                std::array::from_fn(|term| profile.terms[term] - reference_terms[term]);
            for (squares, own) in self.squares.iter_mut().zip(excess) {
                add_scaled(squares, &excess, confidence * pull * own);
            }
            add_scaled(&mut self.right, &excess, confidence * deviation);
            let squares = profile.terms.map(|term| term * term);
            add_scaled(&mut self.scale, &squares, confidence * pull);
        }
    }

    fn add(mut self, other: &Self) -> Self {
        for (squares, others) in self.squares.iter_mut().zip(&other.squares) {
            add_scaled(squares, others, 1.0);
        }
        add_scaled(&mut self.right, &other.right, 1.0);
        add_scaled(&mut self.scale, &other.scale, 1.0);
        self
    }

    /// The non-negative coefficients with the least squared error: of the subsets
    /// of terms whose own solution is non-negative, the one that explains the most.
    fn solve(&self) -> Terms {
        let mut best = (0.0, Terms::default());
        for subset in 1..1_usize << TERMS {
            let members = (0..TERMS)
                .filter(|term| subset >> term & 1 == 1)
                .collect::<Vec<_>>();
            let Some(coefficients) = self.solve_for(&members) else {
                continue;
            };
            let explained = dot(&coefficients, &self.right);
            if coefficients.iter().all(|value| *value >= 0.0) && explained > best.0 {
                best = (explained, coefficients);
            }
        }
        best.1
    }

    /// The coefficients of `members` alone; none when one of them does not vary
    /// or they do not vary independently.
    fn solve_for(&self, members: &[usize]) -> Option<Terms> {
        let mut squares = self.squares;
        let mut right = self.right;
        for (index, &pivot) in members.iter().enumerate() {
            let own = squares[pivot];
            if own[pivot] <= SINGULAR * self.scale[pivot] {
                return None;
            }
            for &term in &members[index + 1..] {
                let factor = squares[term][pivot] / own[pivot];
                add_scaled(&mut squares[term], &own, -factor);
                right[term] -= factor * right[pivot];
            }
        }
        let mut solution = Terms::default();
        for &term in members.iter().rev() {
            solution[term] = (right[term] - dot(&squares[term], &solution)) / squares[term][term];
        }
        Some(solution)
    }
}
