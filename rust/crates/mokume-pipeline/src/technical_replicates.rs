use crate::{HashMap, SdrfTable};
use std::hash::Hash;

/// The technical replicate of a run: its position among the replicates of the
/// sample, in ascending replicate number, and the number of replicates.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct TechnicalReplicate {
    pub(crate) index: u32,
    pub(crate) count: u32,
}

/// Samples with more than one technical replicate in the SDRF, each with its
/// replicate numbers in ascending order (runs without one form a replicate).
#[derive(Debug, Default)]
pub(crate) struct ReplicatedSamples(HashMap<String, Vec<Option<u32>>>);

impl ReplicatedSamples {
    pub(crate) fn new(sdrf: Option<&SdrfTable>) -> Self {
        let mut replicates = HashMap::<&str, Vec<Option<u32>>>::new();
        for record in sdrf.into_iter().flat_map(SdrfTable::records) {
            let sample = replicates
                .entry(record.sample_accession.as_str())
                .or_default();
            if let Err(index) = sample.binary_search(&record.technical_replicate) {
                sample.insert(index, record.technical_replicate);
            }
        }
        Self(
            replicates
                .into_iter()
                .filter(|(_, replicates)| replicates.len() > 1)
                .map(|(sample, replicates)| (sample.to_owned(), replicates))
                .collect(),
        )
    }

    /// `None` for a sample with one technical replicate.
    pub(crate) fn replicate(
        &self,
        sample: &str,
        replicate: Option<u32>,
    ) -> Option<TechnicalReplicate> {
        let replicates = self.0.get(sample)?;
        let index = replicates.binary_search(&replicate).ok()?;
        Some(TechnicalReplicate {
            index: index as u32,
            count: replicates.len() as u32,
        })
    }
}

/// Where the replicate maxima of one key start, and how many replicates it has.
#[derive(Clone, Copy, Debug)]
struct Slots {
    start: usize,
    count: u32,
}

/// Maxima for ions in samples with multiple technical replicates: one slot per
/// replicate of the sample, NaN until the ion is observed there. Measured
/// values are never NaN.
#[derive(Debug)]
pub(crate) struct ReplicateMaxima<K, const N: usize> {
    slots: HashMap<K, Slots>,
    values: Vec<[f64; N]>,
}

impl<K, const N: usize> Default for ReplicateMaxima<K, N> {
    fn default() -> Self {
        Self {
            slots: HashMap::new(),
            values: Vec::new(),
        }
    }
}

impl<K: Eq + Hash, const N: usize> ReplicateMaxima<K, N> {
    pub(crate) fn push(&mut self, key: K, replicate: TechnicalReplicate, values: [f64; N]) {
        let arena = &mut self.values;
        let slots = *self.slots.entry(key).or_insert_with(|| {
            let start = arena.len();
            arena.resize(start + replicate.count as usize, [f64::NAN; N]);
            Slots {
                start,
                count: replicate.count,
            }
        });
        let maxima = &mut arena[slots.start + replicate.index as usize];
        for (current, value) in maxima.iter_mut().zip(values) {
            if current.is_nan() || value > *current {
                *current = value;
            }
        }
    }

    /// The mean of the observed replicate maxima of each key, added in
    /// replicate order.
    pub(crate) fn take_means(&mut self) -> impl Iterator<Item = (K, [f64; N])> + use<K, N> {
        let values = std::mem::take(&mut self.values);
        std::mem::take(&mut self.slots)
            .into_iter()
            .map(move |(key, slots)| {
                let mut mean = [0.0; N];
                let mut observed = 0_usize;
                let maxima = &values[slots.start..slots.start + slots.count as usize];
                for maxima in maxima.iter().filter(|maxima| !maxima[0].is_nan()) {
                    for (sum, value) in mean.iter_mut().zip(maxima) {
                        *sum += value;
                    }
                    observed += 1;
                }
                mean.iter_mut().for_each(|sum| *sum /= observed as f64);
                (key, mean)
            })
    }
}

#[cfg(test)]
mod tests {
    use super::{ReplicateMaxima, ReplicatedSamples, TechnicalReplicate};
    use crate::{Result, SdrfTable};

    #[test]
    fn samples_need_two_distinct_replicates() -> Result<()> {
        let no_replicates = SdrfTable::from_reader(
            b"source name\tcomment[data file]\nA\ta1.raw\nA\ta2.raw\n".as_slice(),
        )?;
        assert!(ReplicatedSamples::new(None).replicate("A", None).is_none());
        assert!(
            ReplicatedSamples::new(Some(&no_replicates))
                .replicate("A", None)
                .is_none()
        );

        let input = concat!(
            "source name\tcomment[data file]\tcomment[fraction identifier]\tcomment[technical replicate]\n",
            "A\ta1.raw\t1\t2\n",
            "A\ta2.raw\t2\t2\n",
            "B\tb1.raw\t1\t4\n",
            "B\tb2.raw\t1\t2\n",
            "C\tc1.raw\t1\t\n",
            "C\tc2.raw\t2\t\n",
            "D\td1.raw\t1\t\n",
            "D\td2.raw\t2\t1\n",
        );
        let samples = ReplicatedSamples::new(Some(&SdrfTable::from_reader(input.as_bytes())?));
        let replicate = |index, count| Some(TechnicalReplicate { index, count });
        assert_eq!(samples.replicate("A", Some(2)), None);
        assert_eq!(samples.replicate("B", Some(2)), replicate(0, 2));
        assert_eq!(samples.replicate("B", Some(4)), replicate(1, 2));
        assert_eq!(samples.replicate("C", None), None);
        assert_eq!(samples.replicate("D", None), replicate(0, 2));
        assert_eq!(samples.replicate("D", Some(1)), replicate(1, 2));
        Ok(())
    }

    #[test]
    fn ions_keep_the_maximum_within_each_observed_replicate() {
        let mut maxima = ReplicateMaxima::default();
        for (ion, observations, expected) in [
            (0, &[(0, 10.0), (0, 20.0)][..], 20.0),
            (1, &[(1, 40.0), (0, 20.0)][..], 30.0),
            (2, &[(1, 40.0), (0, 10.0), (1, 30.0), (0, 20.0)][..], 30.0),
            (3, &[(1, 17.0)][..], 17.0),
        ] {
            for &(index, intensity) in observations {
                maxima.push(ion, TechnicalReplicate { index, count: 3 }, [intensity]);
            }
            assert_eq!(maxima.take_means().next(), Some((ion, [expected])));
        }
    }

    #[test]
    fn replicate_means_add_values_in_replicate_order() {
        let mut maxima = ReplicateMaxima::default();
        for (index, intensity) in [(2, 1e16), (1, 1.0), (0, 1.0)] {
            maxima.push(0, TechnicalReplicate { index, count: 3 }, [intensity]);
        }
        let mean = (2.0 + 1e16) / 3.0;
        assert_eq!(maxima.take_means().next(), Some((0, [mean])));
    }
}
