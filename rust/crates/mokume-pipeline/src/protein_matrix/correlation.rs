use crate::plex::{condition_by_sample, is_reference_condition};
use crate::protein_matrix::{ProteinMatrix, ProteinValues, is_observed};
use crate::{
    HashMap, MIN_SAMPLE_CORRELATION_OVERLAP, ProteinId, Result, SampleId, SdrfTable, info,
    invalid_input,
};

fn pearson_correlation(pairs: &[(f64, f64)]) -> Option<f64> {
    if pairs.len() < MIN_SAMPLE_CORRELATION_OVERLAP {
        return None;
    }
    let count = pairs.len() as f64;
    let (sum_left, sum_right) = pairs
        .iter()
        .fold((0.0, 0.0), |(left, right), (x, y)| (left + x, right + y));
    let mean_left = sum_left / count;
    let mean_right = sum_right / count;
    let (covariance, variance_left, variance_right) = pairs.iter().fold(
        (0.0, 0.0, 0.0),
        |(covariance, variance_left, variance_right), (x, y)| {
            let centered_left = x - mean_left;
            let centered_right = y - mean_right;
            (
                covariance + centered_left * centered_right,
                variance_left + centered_left * centered_left,
                variance_right + centered_right * centered_right,
            )
        },
    );
    let denominator = (variance_left * variance_right).sqrt();
    (denominator > 0.0)
        .then(|| (covariance / denominator).clamp(-1.0, 1.0))
        .filter(|correlation| correlation.is_finite())
}

fn pairwise_correlation(
    left: &[f64],
    right: &[f64],
    pairs: &mut Vec<(f64, f64)>,
) -> (Option<f64>, usize) {
    pairs.clear();
    pairs.extend(
        left.iter()
            .copied()
            .zip(right.iter().copied())
            .filter(|(x, y)| x.is_finite() && y.is_finite()),
    );
    (pearson_correlation(pairs), pairs.len())
}

impl ProteinMatrix {
    pub(crate) fn sample_columns(&self, drop_empty_samples: bool) -> Vec<(SampleId, &str)> {
        let value_samples = drop_empty_samples.then(|| self.values.sample_ids());
        let mut samples = self
            .samples
            .iter()
            .filter(|(sample, _)| {
                !self.excluded_samples.contains(sample)
                    && value_samples
                        .as_ref()
                        .is_none_or(|value_samples| value_samples.contains(sample))
            })
            .collect::<Vec<_>>();
        samples.sort_by(|left, right| left.1.cmp(right.1));
        samples
    }

    fn correlation_proteins(&self) -> Vec<ProteinId> {
        // Pearson sums depend on the order of their terms.
        let mut proteins = self.allowed_proteins.iter().copied().collect::<Vec<_>>();
        proteins.sort_unstable();
        proteins
    }

    fn correlation_columns(
        &self,
        proteins: &[ProteinId],
        samples: &[SampleId],
        values_are_log2: bool,
    ) -> Vec<Vec<f64>> {
        let log2_or_missing = |value: f64| {
            if !is_observed(value, values_are_log2) {
                f64::NAN
            } else if values_are_log2 {
                value
            } else {
                value.log2()
            }
        };
        match &self.values {
            ProteinValues::Cells(_) => samples
                .iter()
                .map(|&sample| {
                    proteins
                        .iter()
                        .map(|&protein| {
                            self.value(protein, sample)
                                .map_or(f64::NAN, log2_or_missing)
                        })
                        .collect()
                })
                .collect(),
            ProteinValues::Rows(rows) => {
                let mut columns = vec![vec![f64::NAN; proteins.len()]; samples.len()];
                let sample_index = samples
                    .iter()
                    .enumerate()
                    .map(|(i, &id)| (id, i))
                    .collect::<HashMap<_, _>>();
                for (i, protein) in proteins.iter().enumerate() {
                    if let Some(row) = rows.get(protein) {
                        // Match value()'s first entry if a row contains a duplicate sample.
                        for (sample, value) in row.iter().rev() {
                            if let Some(&column) = sample_index.get(sample) {
                                columns[column][i] = log2_or_missing(*value);
                            }
                        }
                    }
                }
                columns
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn pairwise_sample_correlation(
        &self,
        left: SampleId,
        right: SampleId,
        values_are_log2: bool,
    ) -> (Option<f64>, usize) {
        let proteins = self.correlation_proteins();
        let columns = self.correlation_columns(&proteins, &[left, right], values_are_log2);
        pairwise_correlation(&columns[0], &columns[1], &mut Vec::new())
    }

    fn biological_samples_by_condition(
        &self,
        sdrf: &SdrfTable,
        drop_empty_samples: bool,
    ) -> Result<HashMap<String, Vec<(SampleId, String)>>> {
        let condition_by_sample = condition_by_sample(sdrf);
        let samples = self
            .sample_columns(drop_empty_samples)
            .into_iter()
            .map(|(sample, name)| {
                condition_by_sample
                    .get(name)
                    .map(|condition| (sample, name.to_owned(), condition.clone()))
                    .ok_or_else(|| {
                        invalid_input(format!(
                            "sample correlation filtering found no condition metadata for `{name}`"
                        ))
                    })
            })
            .collect::<Result<Vec<_>>>()?;
        let mut grouped = HashMap::<String, Vec<(SampleId, String)>>::new();
        for (sample, name, condition) in samples {
            if !is_reference_condition(&condition) {
                grouped.entry(condition).or_default().push((sample, name));
            }
        }
        if grouped.is_empty() {
            return Err(invalid_input(
                "sample correlation filtering found no biological samples with condition metadata",
            ));
        }
        Ok(grouped)
    }

    pub(crate) fn apply_sample_correlation_filter(
        &mut self,
        sdrf: Option<&SdrfTable>,
        threshold: f64,
        drop_empty_samples: bool,
        values_are_log2: bool,
    ) -> Result<()> {
        let sdrf = sdrf
            .ok_or_else(|| invalid_input("sample correlation filtering requires --sdrf option"))?;
        let samples_by_condition =
            self.biological_samples_by_condition(sdrf, drop_empty_samples)?;
        let conditions = samples_by_condition.iter().collect::<Vec<_>>();
        let samples = conditions
            .iter()
            .flat_map(|(_, samples)| samples.iter().map(|(id, _)| *id))
            .collect::<Vec<_>>();
        let columns =
            self.correlation_columns(&self.correlation_proteins(), &samples, values_are_log2);
        let mut remaining_columns = columns.as_slice();
        let mut excluded = Vec::new();
        for (condition, condition_samples) in conditions {
            if condition_samples.len() < 2 {
                return Err(invalid_input(format!(
                    "sample correlation filtering requires at least two samples in condition `{condition}`"
                )));
            }
            let (columns, remaining) = remaining_columns.split_at(condition_samples.len());
            remaining_columns = remaining;
            exclude_by_correlation(
                columns,
                condition_samples,
                condition,
                threshold,
                &mut excluded,
            )?;
        }
        info!(
            evaluated_samples = samples.len(),
            excluded_samples = excluded.len(),
            threshold,
            "sample correlation filtering complete"
        );
        self.excluded_samples.extend(excluded);
        Ok(())
    }
}

fn exclude_by_correlation(
    columns: &[Vec<f64>],
    samples: &[(SampleId, String)],
    condition: &str,
    threshold: f64,
    excluded: &mut Vec<SampleId>,
) -> Result<()> {
    let mut pairs = Vec::with_capacity(columns[0].len());
    let mut sums = vec![-0.0; samples.len()];
    // Visiting only the upper triangle adds each sample's peers in their original order.
    for (left, (sample, name)) in samples.iter().enumerate() {
        for (right, (_, peer_name)) in samples.iter().enumerate().skip(left + 1) {
            let (correlation, overlap) =
                pairwise_correlation(&columns[left], &columns[right], &mut pairs);
            let correlation = correlation.ok_or_else(|| {
                invalid_input(format!(
                    "sample correlation between `{name}` and `{peer_name}` in condition `{condition}` is undefined: {overlap} pairwise-complete usable proteins (minimum {MIN_SAMPLE_CORRELATION_OVERLAP})"
                ))
            })?;
            sums[left] += correlation;
            sums[right] += correlation;
        }
        let mean_correlation = sums[left] / (samples.len() - 1) as f64;
        info!(
            sample = name,
            condition,
            mean_correlation,
            peers = samples.len() - 1,
            threshold,
            "sample correlation QC"
        );
        if mean_correlation < threshold {
            excluded.push(*sample);
        }
    }
    Ok(())
}
