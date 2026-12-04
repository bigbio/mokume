//! ComBat on matrices with missing values.

use mokume_stats::batch::{ComBatParams, combat};

#[derive(serde::Deserialize)]
struct MissingCase {
    name: String,
    data: Vec<Vec<Option<f64>>>,
    batch: Vec<usize>,
    mean_only: bool,
    expected: Vec<Vec<Option<f64>>>,
}

fn with_nan(rows: &[Vec<Option<f64>>]) -> Vec<Vec<f64>> {
    rows.iter()
        .map(|row| row.iter().map(|value| value.unwrap_or(f64::NAN)).collect())
        .collect()
}

#[test]
fn missing_values_match_sva_3_58_0() -> Result<(), Box<dyn std::error::Error>> {
    let cases: Vec<MissingCase> =
        serde_json::from_str(include_str!("data/combat_missing_sva_3_58_0.json"))?;
    for case in cases {
        let params = ComBatParams {
            mean_only: case.mean_only,
            ..ComBatParams::default()
        };
        let actual = combat(&with_nan(&case.data), &case.batch, None, params);
        assert_eq!(actual.len(), case.expected.len(), "{}", case.name);
        for (i, (row, expected)) in actual.iter().zip(&case.expected).enumerate() {
            assert_eq!(row.len(), expected.len(), "{}[{i}]", case.name);
            for (j, (&a, e)) in row.iter().zip(expected).enumerate() {
                match e {
                    None => assert!(a.is_nan(), "{}[{i},{j}] must stay missing", case.name),
                    Some(e) => assert!(
                        (a - e).abs() <= 1e-9 + 1e-9 * e.abs(),
                        "{}[{i},{j}]: {a} != {e}",
                        case.name
                    ),
                }
            }
        }
    }
    Ok(())
}

/// Deterministic standard-normal draws (SplitMix64 and Box-Muller).
struct Normal(u64);

impl Normal {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    fn draw(&mut self) -> f64 {
        let (u, v) = (self.uniform(), self.uniform());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }
}

/// Feature rows over `batch` with a per-feature level, the batch shifts and
/// unit-scale noise.
fn simulate(rng: &mut Normal, features: usize, batch: &[usize], shifts: &[f64]) -> Vec<Vec<f64>> {
    (0..features)
        .map(|_| {
            let level = 20.0 + 2.0 * rng.draw();
            batch
                .iter()
                .map(|&k| level + shifts[k] + 0.5 * rng.draw())
                .collect()
        })
        .collect()
}

/// Mean difference between the batch-1 and batch-0 means of each row.
fn batch_gap(rows: &[Vec<f64>], batch: &[usize]) -> f64 {
    let batch_mean = |row: &[f64], k: usize| {
        let values = row
            .iter()
            .zip(batch)
            .filter(|&(_, &label)| label == k)
            .map(|(&value, _)| value)
            .collect::<Vec<_>>();
        values.iter().sum::<f64>() / values.len() as f64
    };
    rows.iter()
        .map(|row| batch_mean(row, 1) - batch_mean(row, 0))
        .sum::<f64>()
        / rows.len() as f64
}

#[test]
fn proteins_absent_from_a_batch_are_corrected_in_the_others() {
    // 300 proteins in 3 batches of 4 samples with batch shifts 0, +2 and -1.5;
    // the first 30 proteins are absent from batch 2.
    let batch = (0..12).map(|n| n / 4).collect::<Vec<_>>();
    let mut data = simulate(&mut Normal(7), 300, &batch, &[0.0, 2.0, -1.5]);
    for row in &mut data[..30] {
        row[8..].fill(f64::NAN);
    }

    let corrected = combat(&data, &batch, None, ComBatParams::default());

    assert!((batch_gap(&data[..30], &batch) - 2.0).abs() < 0.3);
    assert!(batch_gap(&corrected[..30], &batch).abs() < 0.2);
    assert!(batch_gap(&corrected[30..], &batch).abs() < 0.2);
    for (row, input) in corrected.iter().zip(&data) {
        for (value, original) in row.iter().zip(input) {
            assert_eq!(value.is_nan(), original.is_nan());
        }
    }
}

#[test]
fn features_without_a_batch_contrast_are_returned_unchanged() {
    let nan = f64::NAN;
    let batch = [0, 0, 0, 1, 1, 1];
    let mut data = simulate(&mut Normal(11), 20, &batch, &[0.0, 1.0]);
    let one_batch = vec![1.0, 2.0, 3.0, nan, nan, nan];
    let no_spread = vec![1.0, nan, nan, 2.0, nan, nan];
    let single_observation = vec![1.0, 1.5, 2.5, 5.0, nan, nan];
    data.extend([one_batch, no_spread, single_observation]);

    let corrected = combat(&data, &batch, None, ComBatParams::default());

    for i in [20, 21] {
        let same = corrected[i]
            .iter()
            .zip(&data[i])
            .all(|(a, b)| a.to_bits() == b.to_bits());
        assert!(same, "row {i} changed: {:?}", corrected[i]);
    }
    let observed = corrected[22][..4].iter();
    assert!(observed.clone().all(|value| value.is_finite()));
    assert!(observed.zip(&data[22]).any(|(a, b)| a != b));
    assert!(corrected[22][4..].iter().all(|value| value.is_nan()));
}
