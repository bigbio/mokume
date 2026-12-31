//! The log2 offset of every sample from the ratios of its proteins.
//!
//! The value of a protein in a sample is its own level plus the offset of the
//! sample. The level is its mean over the samples that have it, less their
//! offsets, and the offset is the median over the proteins of what is left. A
//! protein that changes moves this median by one rank, however large its change
//! and wherever its level lies, so the offsets hold as long as most proteins do
//! not change in one direction. The median of the levels moves with every
//! changing or missing protein that crosses it.

use crate::median_finite;

const TOLERANCE: f64 = 1e-6;
const MAX_ROUNDS: usize = 100;

/// The offsets of the columns of `rows`, NaN where a protein is missing. Their
/// median is 0, so a blank channel does not move the other samples. Proteins in
/// one sample say nothing about it; a sample that shares no protein gets the
/// offset 0.
pub(super) fn sample_offsets(rows: &[Vec<f64>], samples: usize) -> Vec<f64> {
    let mut offsets = vec![0.0; samples];
    let mut largest = 0.0;
    for _ in 0..MAX_ROUNDS {
        let mut left = vec![Vec::new(); samples];
        for row in rows {
            let own = row
                .iter()
                .zip(&offsets)
                .map(|(value, offset)| value - offset);
            let own = own.filter(|value| value.is_finite()).collect::<Vec<_>>();
            if own.len() < 2 {
                continue;
            }
            let level = own.iter().sum::<f64>() / own.len() as f64;
            for (left, value) in left.iter_mut().zip(row) {
                if value.is_finite() {
                    left.push(value - level);
                }
            }
        }
        let medians = left.iter_mut().map(median_finite).collect::<Vec<_>>();
        let mut shared = medians.iter().flatten().copied().collect::<Vec<_>>();
        let typical = median_finite(&mut shared).unwrap_or(0.0);
        let next = medians
            .iter()
            .map(|median| median.map_or(0.0, |median| median - typical))
            .collect::<Vec<_>>();
        let moves = next
            .iter()
            .zip(&offsets)
            .map(|(new, old)| (new - old).abs());
        largest = moves.fold(0.0, f64::max);
        offsets = next;
        if largest < TOLERANCE {
            return offsets;
        }
    }
    tracing::warn!(
        rounds = MAX_ROUNDS,
        last_change = largest,
        "The sample offsets did not settle; some samples may share too few proteins"
    );
    offsets
}
