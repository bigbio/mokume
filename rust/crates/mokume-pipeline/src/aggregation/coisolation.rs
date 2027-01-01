//! The error that co-isolated peptides leave in the ratios of `vref-median`.
//!
//! A share `E` of a row's signal comes from peptides isolated together with the
//! identified one (see [`weights`](super::weights)) and adds the mean channel
//! profile `m` of the plex. That shifts the log2 ratios of a protein by about
//! `log2(e) * E * m / u`, where `u` is the profile of a protein that does not
//! change. All channels of a plex get this signal in the same scans, so what of
//! it differs between two groups is the same in all replicates and their
//! variance does not show it.
//!
//! For a contrast with the coefficients `a` of the samples (`1/n` in group A,
//! `-1/n` in group B) the variance that a protein misses is
//!
//! `log2(e)^2 * ((sum_q E_q * D_q)^2 + sum_q S_q * V_q - R)`
//!
//! over the plexes `q` with rows of the protein. `D_q = sum a * m / u` is the
//! shift of the mean profile and `V_q` the variance of `sum a * p / u` over the
//! proteins, since the peptides behind one row have the profiles `p` of single
//! proteins and not the mean one. `E_q` is the weighted mean share of the rows
//! and `S_q = sum (w * E)^2 / (sum w)^2` what is left of single shares in it.
//!
//! `R` is the part of both terms that the replicates do show: `m / u` and `p / u`
//! also differ between the samples of one group, as between patients. With
//! their variances `s_m^2` and `s_p^2` within the group of each sample, the
//! latter as the mean over the proteins,
//! `R = sum_q sum a^2 * (E_q^2 * s_m^2 + S_q * s_p^2)`. The shares of a plex sum
//! to 1, so these are the variances within the plexes; only a group with one
//! sample in each plex takes the one between them.
//!
//! The variance of a single protein says little about its own error, so a
//! contrast takes the mean over its proteins, or 0 if it is negative.

use crate::aggregation::vref::{ProteinRows, WeightedRow};
use crate::aggregation::weights::Plexes;
use crate::{BTreeMap, HashMap, HashSet, ProteinId, SampleId, median_finite, warn};
use mokume_stats::de::MIN_PER_GROUP;
use std::f64::consts::LOG2_E;

/// The added signal of the rows of one protein in one plex.
#[derive(Debug, Clone, Copy)]
struct Share {
    plex: usize,
    mean: f64,
    squares: f64,
}

/// The value of one protein in all samples of a plex, with the number of its
/// rows.
#[derive(Debug)]
struct Profile {
    protein: ProteinId,
    rows: f64,
    values: Vec<f64>,
}

/// The samples of a plex, with `m / u`, the `p / u` of the proteins and their
/// covariance.
#[derive(Debug)]
struct PlexError {
    samples: Vec<SampleId>,
    mean: Vec<f64>,
    covariance: Vec<Vec<f64>>,
    profiles: Vec<Profile>,
}

/// The variances `s_m^2` and `s_p^2` within a group.
#[derive(Debug, Clone, Copy)]
struct Scatter {
    mean: f64,
    profile: f64,
}

#[derive(Debug)]
pub(crate) struct Coisolation {
    plexes: Vec<PlexError>,
    shares: HashMap<ProteinId, Vec<Share>>,
}

impl Coisolation {
    /// The mean variance over the proteins of a contrast. `rows` pairs a protein
    /// with its log2 values in `samples`, NaN where missing, group A in the first
    /// `n_a`. `None` without a testable protein.
    pub(crate) fn contrast_variance<'a>(
        &self,
        samples: &[SampleId],
        n_a: usize,
        rows: impl Iterator<Item = (ProteinId, &'a [f64])>,
    ) -> Option<f64> {
        let (group_a, group_b) = samples.split_at(n_a);
        let scatter = [group_a, group_b]
            .into_iter()
            .flat_map(|group| {
                let scatter = self.scatter(&group.iter().copied().collect());
                group.iter().map(move |sample| (*sample, scatter))
            })
            .collect::<HashMap<_, _>>();
        let variances = rows
            .filter_map(|(protein, values)| {
                let shares = self.shares.get(&protein)?;
                let coefficients = coefficients(samples, values, n_a)?;
                Some(self.variance(shares, &coefficients, &scatter))
            })
            .collect::<Vec<_>>();
        let count = variances.len() as f64;
        (!variances.is_empty()).then(|| (variances.iter().sum::<f64>() / count).max(0.0))
    }

    fn scatter(&self, group: &HashSet<SampleId>) -> Scatter {
        let mut means = Vec::new();
        let mut proteins = BTreeMap::<ProteinId, (f64, Vec<Vec<f64>>)>::new();
        for plex in self.plexes.iter().filter(|plex| !plex.profiles.is_empty()) {
            let columns = (0..plex.samples.len())
                .filter(|column| group.contains(&plex.samples[*column]))
                .collect::<Vec<_>>();
            if columns.is_empty() {
                continue;
            }
            let select = |values: &[f64]| columns.iter().map(|column| values[*column]).collect();
            means.push(select(&plex.mean));
            for profile in &plex.profiles {
                let (rows, values) = proteins.entry(profile.protein).or_default();
                *rows += profile.rows;
                values.push(select(&profile.values));
            }
        }
        let [sum, total] = proteins
            .values()
            .filter_map(|(rows, values)| Some((rows, variance_within(values)?)))
            .fold([0.0; 2], |[sum, total], (rows, variance)| {
                [sum + rows * variance, total + rows]
            });
        Scatter {
            mean: variance_within(&means).unwrap_or(0.0),
            profile: if total > 0.0 { sum / total } else { 0.0 },
        }
    }

    fn variance(
        &self,
        shares: &[Share],
        coefficients: &HashMap<SampleId, f64>,
        scatter: &HashMap<SampleId, Scatter>,
    ) -> f64 {
        let mut plexes_of = HashMap::<SampleId, f64>::new();
        for share in shares {
            for sample in &self.plexes[share.plex].samples {
                *plexes_of.entry(*sample).or_default() += 1.0;
            }
        }
        let mut shift = 0.0;
        let mut spread = 0.0;
        let mut shown = 0.0;
        for share in shares {
            let plex = &self.plexes[share.plex];
            if plex.profiles.is_empty() {
                continue;
            }
            let mut own = plex
                .samples
                .iter()
                .map(|sample| coefficients.get(sample).unwrap_or(&0.0) / plexes_of[sample])
                .collect::<Vec<_>>();
            let mean = own.iter().sum::<f64>() / own.len() as f64;
            own.iter_mut().for_each(|value| *value -= mean);
            shift += share.mean * dot(&own, &plex.mean);
            let rows = plex.covariance.iter().map(|row| dot(row, &own));
            spread += share.squares * rows.zip(&own).map(|(row, own)| row * own).sum::<f64>();
            for (sample, own) in plex.samples.iter().zip(&own) {
                if let Some(within) = scatter.get(sample) {
                    let variance =
                        share.mean * share.mean * within.mean + share.squares * within.profile;
                    shown += own * own * variance;
                }
            }
        }
        LOG2_E * LOG2_E * (shift * shift + spread - shown)
    }
}

/// `1/n` for the values of group A and `-1/n` for those of group B; `None` for a
/// protein that the t-test leaves out.
fn coefficients(
    samples: &[SampleId],
    values: &[f64],
    n_a: usize,
) -> Option<HashMap<SampleId, f64>> {
    let (group_a, group_b) = values.split_at(n_a);
    let count = |group: &[f64]| group.iter().filter(|value| value.is_finite()).count();
    let counts = [count(group_a), count(group_b)];
    if counts.iter().any(|count| *count < MIN_PER_GROUP) {
        return None;
    }
    let [for_a, for_b] = counts.map(|count| 1.0 / count as f64);
    Some(
        samples
            .iter()
            .zip(values)
            .enumerate()
            .filter(|(_, (_, value))| value.is_finite())
            .map(|(column, (sample, _))| (*sample, if column < n_a { for_a } else { -for_b }))
            .collect(),
    )
}

/// The variance within the plexes, or over all values if no plex has two.
/// `None` for fewer than two values.
fn variance_within(plexes: &[Vec<f64>]) -> Option<f64> {
    let pooled = plexes.concat();
    let own = plexes.iter().map(Vec::as_slice).collect::<Vec<_>>();
    [own, vec![pooled.as_slice()]]
        .into_iter()
        .find_map(|groups| {
            let free = groups.iter().map(|group| group.len().saturating_sub(1));
            let free = free.sum::<usize>();
            let squares = groups.iter().map(|group| {
                let mean = group.iter().sum::<f64>() / group.len() as f64;
                group
                    .iter()
                    .map(|value| (value - mean).powi(2))
                    .sum::<f64>()
            });
            (free > 0).then(|| squares.sum::<f64>() / free as f64)
        })
}

fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter()
        .zip(right)
        .map(|(left, right)| left * right)
        .sum()
}

/// Collects the shares and the profiles of the proteins.
pub(crate) struct CoisolationBuilder {
    plexes: Plexes,
    /// Per plex, the log2 values of the proteins that have all its samples.
    profiles: Vec<Vec<Profile>>,
    shares: HashMap<ProteinId, Vec<Share>>,
}

impl CoisolationBuilder {
    pub(crate) fn new(proteins: &[(ProteinId, ProteinRows)]) -> Self {
        let plexes = Plexes::new(proteins);
        Self {
            profiles: plexes.samples.iter().map(|_| Vec::new()).collect(),
            plexes,
            shares: HashMap::new(),
        }
    }

    /// Add a protein with its weighted rows and its log2 value in each sample.
    pub(crate) fn add(
        &mut self,
        protein: ProteinId,
        rows: &[WeightedRow<'_>],
        profile: &HashMap<SampleId, f64>,
    ) {
        let mut sums = BTreeMap::<usize, [f64; 4]>::new();
        for (row, weight) in rows {
            let share = 1.0 - weight.sqrt();
            let added = weight * share;
            let sums = sums.entry(self.plexes.whole_of(row.run)).or_default();
            for (sum, value) in sums.iter_mut().zip([1.0, *weight, added, added * added]) {
                *sum += value;
            }
        }
        let shares = self.shares.entry(protein).or_default();
        for (plex, [rows, weight, added, squares]) in sums {
            shares.push(Share {
                plex,
                mean: added / weight,
                squares: squares / (weight * weight),
            });
            let samples = self.plexes.samples[plex].iter();
            let values = samples.map(|sample| profile.get(sample).copied());
            if let Some(values) = values.collect::<Option<Vec<_>>>() {
                self.profiles[plex].push(Profile {
                    protein,
                    rows,
                    values,
                });
            }
        }
    }

    pub(crate) fn finish(self) -> Coisolation {
        let Plexes { samples, means, .. } = self.plexes;
        let plexes = samples.into_iter().zip(means).zip(self.profiles);
        let plexes = plexes
            .map(|((samples, mean), profiles)| PlexError::new(samples, &mean, profiles))
            .collect::<Vec<_>>();
        let shares = self.shares.values().flatten();
        let unknown = shares
            .map(|share| share.plex)
            .filter(|plex| plexes[*plex].profiles.is_empty())
            .collect::<HashSet<_>>();
        if !unknown.is_empty() {
            warn!(
                plexes = unknown.len(),
                "no PSM shows all channels of some plexes, so the test of differences leaves out the error of their co-isolated peptides"
            );
        }
        Coisolation {
            plexes,
            shares: self.shares,
        }
    }
}

impl PlexError {
    /// A plex without a complete row or protein has no profiles to compare, and
    /// no error.
    fn new(samples: Vec<SampleId>, mean: &[f64], mut profiles: Vec<Profile>) -> Self {
        let size = samples.len();
        let mut plex = Self {
            samples,
            mean: vec![0.0; size],
            covariance: vec![vec![0.0; size]; size],
            profiles: Vec::new(),
        };
        if profiles.is_empty() || mean.iter().any(|share| !share.is_finite()) {
            return plex;
        }
        let unchanged = unchanged_profile(size, &profiles);
        for ((relative, share), unchanged) in plex.mean.iter_mut().zip(mean).zip(&unchanged) {
            *relative = share / unchanged;
        }
        for profile in &mut profiles {
            profile.values = shares(profile.values.iter().copied());
            for (value, unchanged) in profile.values.iter_mut().zip(&unchanged) {
                *value /= unchanged;
            }
        }
        plex.covariance = covariance(size, &profiles);
        plex.profiles = profiles;
        plex
    }
}

/// The covariance of the samples over the proteins, each counted by its rows.
fn covariance(size: usize, profiles: &[Profile]) -> Vec<Vec<f64>> {
    let total = profiles.iter().map(|profile| profile.rows).sum::<f64>();
    let average = (0..size)
        .map(|sample| {
            let sum = profiles
                .iter()
                .map(|profile| profile.rows * profile.values[sample]);
            sum.sum::<f64>() / total
        })
        .collect::<Vec<_>>();
    let mut covariance = vec![vec![0.0; size]; size];
    for profile in profiles {
        let centred = profile.values.iter().zip(&average);
        let centred = centred
            .map(|(value, average)| value - average)
            .collect::<Vec<_>>();
        for (sums, left) in covariance.iter_mut().zip(&centred) {
            for (sum, right) in sums.iter_mut().zip(&centred) {
                *sum += profile.rows / total * left * right;
            }
        }
    }
    covariance
}

/// The median over the proteins of each sample's log2 value against the mean of
/// its protein, as shares of the plex.
fn unchanged_profile(size: usize, profiles: &[Profile]) -> Vec<f64> {
    shares((0..size).map(|sample| {
        let mut centred = profiles
            .iter()
            .map(|profile| &profile.values)
            .map(|values| values[sample] - values.iter().sum::<f64>() / size as f64)
            .collect::<Vec<_>>();
        median_finite(&mut centred).unwrap_or(0.0)
    }))
}

fn shares(values: impl Iterator<Item = f64>) -> Vec<f64> {
    let mut shares = values.map(f64::exp2).collect::<Vec<_>>();
    let total = shares.iter().sum::<f64>();
    shares.iter_mut().for_each(|share| *share /= total);
    shares
}
