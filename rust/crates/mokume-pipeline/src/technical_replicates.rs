use crate::{HashMap, HashSet, SdrfTable};
use std::hash::Hash;

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) struct TechnicalReplicate(pub(crate) Option<u32>);

pub(crate) fn replicated_samples(sdrf: Option<&SdrfTable>) -> HashSet<String> {
    let Some(sdrf) = sdrf else {
        return HashSet::new();
    };
    let mut first = HashMap::new();
    let mut replicated = HashSet::new();
    for record in sdrf.records() {
        let sample = record.sample_accession.as_str();
        let replicate = record.technical_replicate;
        if *first.entry(sample).or_insert(replicate) != replicate {
            replicated.insert(sample);
        }
    }
    replicated.into_iter().map(str::to_owned).collect()
}

type Maxima<const N: usize> = Vec<(TechnicalReplicate, [f64; N])>;

/// Maxima for ions in samples with multiple technical replicates. Each entry
/// stores only the replicates where the ion was observed.
#[derive(Debug)]
pub(crate) struct ReplicateMaxima<K, const N: usize>(HashMap<K, Maxima<N>>);

impl<K, const N: usize> Default for ReplicateMaxima<K, N> {
    fn default() -> Self {
        Self(HashMap::new())
    }
}

impl<K: Eq + Hash, const N: usize> ReplicateMaxima<K, N> {
    pub(crate) fn push(&mut self, key: K, replicate: TechnicalReplicate, values: [f64; N]) {
        let maxima = self.0.entry(key).or_default();
        match maxima.binary_search_by_key(&replicate, |&(replicate, _)| replicate) {
            Ok(index) => {
                for (current, value) in maxima[index].1.iter_mut().zip(values) {
                    if value > *current {
                        *current = value;
                    }
                }
            }
            Err(index) => maxima.insert(index, (replicate, values)),
        }
    }

    pub(crate) fn take_means(&mut self) -> impl Iterator<Item = (K, [f64; N])> + use<K, N> {
        std::mem::take(&mut self.0)
            .into_iter()
            .map(|(key, maxima)| {
                let mut mean = maxima[0].1;
                if maxima.len() > 1 {
                    for &(_, values) in &maxima[1..] {
                        for (sum, value) in mean.iter_mut().zip(values) {
                            *sum += value;
                        }
                    }
                    mean.iter_mut().for_each(|sum| *sum /= maxima.len() as f64);
                }
                (key, mean)
            })
    }
}

#[cfg(test)]
mod tests {
    use super::{ReplicateMaxima, TechnicalReplicate, replicated_samples};
    use crate::{HashSet, Result, SdrfTable};

    #[test]
    fn samples_need_two_distinct_replicates_to_buffer() -> Result<()> {
        let no_replicates = SdrfTable::from_reader(
            b"source name\tcomment[data file]\nA\ta1.raw\nA\ta2.raw\n".as_slice(),
        )?;
        assert!(replicated_samples(None).is_empty());
        assert!(replicated_samples(Some(&no_replicates)).is_empty());

        let input = concat!(
            "source name\tcomment[data file]\tcomment[fraction identifier]\tcomment[technical replicate]\n",
            "A\ta1.raw\t1\t2\n",
            "A\ta2.raw\t2\t2\n",
            "B\tb1.raw\t1\t2\n",
            "B\tb2.raw\t1\t4\n",
            "C\tc1.raw\t1\t\n",
            "C\tc2.raw\t2\t\n",
            "D\td1.raw\t1\t\n",
            "D\td2.raw\t2\t1\n",
        );
        let table = SdrfTable::from_reader(input.as_bytes())?;
        assert_eq!(
            replicated_samples(Some(&table)),
            HashSet::from(["B".to_owned(), "D".to_owned()])
        );
        Ok(())
    }

    #[test]
    fn ions_keep_the_maximum_within_each_observed_replicate() {
        let mut maxima = ReplicateMaxima::default();
        for (ion, observations, expected) in [
            (0, &[(Some(1), 10.0), (Some(1), 20.0)][..], 20.0),
            (1, &[(Some(2), 40.0), (Some(1), 20.0)][..], 30.0),
            (
                2,
                &[
                    (Some(2), 40.0),
                    (Some(1), 10.0),
                    (Some(2), 30.0),
                    (Some(1), 20.0),
                ][..],
                30.0,
            ),
            (3, &[(Some(2), 17.0)][..], 17.0),
        ] {
            for &(replicate, intensity) in observations {
                maxima.push(ion, TechnicalReplicate(replicate), [intensity]);
            }
            assert_eq!(maxima.take_means().next(), Some((ion, [expected])));
        }
    }

    #[test]
    fn replicate_means_add_values_in_replicate_number_order() {
        let mut maxima = ReplicateMaxima::default();
        for (replicate, intensity) in [(Some(2), 1e16), (Some(1), 1.0), (None, 1.0)] {
            maxima.push(0, TechnicalReplicate(replicate), [intensity]);
        }
        let mean = (2.0 + 1e16) / 3.0;
        assert_eq!(maxima.take_means().next(), Some((0, [mean])));
    }
}
