//! An error that the replicates of a contrast share, added to its t-test.

use super::correct::bh_adjust;
use super::student_t::{student_t_sf, student_t_two_sided_log_pvalue};
use super::{DeResult, StandardError};

/// Add `variance` to the squared standard error of every log2 fold change, for
/// an error that is the same in all replicates and so does not show in their
/// variance. It is taken as known: the degrees of freedom are those of the sum
/// of the two variances (Satterthwaite, Biometrics Bulletin 2:110-114, 1946).
///
/// The p-values are BH-adjusted and the rows sorted again; the caller
/// classifies them. limma's `b` has no counterpart with such an error and
/// becomes NaN. A result without a `standard_error` stays as it is.
pub fn add_shared_variance(results: &mut [DeResult], variance: f64) {
    let mut tested = results
        .iter_mut()
        .filter_map(|row| row.standard_error.map(|error| (row, error)))
        .map(|(row, error)| {
            let own = error.value * error.value;
            let total = own + variance;
            let error = StandardError {
                value: total.sqrt(),
                df: error.df * (total / own).powi(2),
            };
            row.t_statistic = row.log2_fold_change / error.value;
            row.p_value = 2.0 * student_t_sf(row.t_statistic.abs(), error.df);
            row.log_p_value = student_t_two_sided_log_pvalue(row.t_statistic, error.df);
            row.b = f64::NAN;
            row.standard_error = Some(error);
            row
        })
        .collect::<Vec<_>>();
    let p_values = tested.iter().map(|row| row.p_value).collect::<Vec<_>>();
    for (row, adjusted) in tested.iter_mut().zip(bh_adjust(&p_values)) {
        row.adj_p_value = adjusted;
    }
    results.sort_by(|left, right| left.adj_p_value.total_cmp(&right.adj_p_value));
}

#[cfg(test)]
mod tests {
    use super::add_shared_variance;
    use crate::de::student_t::student_t_sf;
    use crate::de::{
        DeResult, DesignContrast, Significance, StandardError, deqms_design, deqms_two_group,
        limma_design, limma_two_group,
    };

    fn row(protein: &str, log2_fold_change: f64, value: f64, df: f64) -> DeResult {
        DeResult {
            protein: protein.to_owned(),
            log2_fold_change,
            p_value: 0.5,
            log_p_value: 0.5_f64.ln(),
            adj_p_value: 0.5,
            t_statistic: log2_fold_change / value,
            ave_expr: 10.0,
            b: 1.0,
            mean_a: 10.0,
            mean_b: 10.0,
            n_a: 3,
            n_b: 3,
            standard_error: Some(StandardError { value, df }),
            significance: Significance::NotTested,
        }
    }

    fn assert_close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() <= 1e-9 * expected.abs().max(1.0),
            "{actual} != {expected}"
        );
    }

    /// t, degrees of freedom and p-values from SciPy.
    #[test]
    fn the_shared_variance_enters_the_t_test() {
        let mut rows = vec![
            row("none", 0.0, 0.3, 5.0),
            row("down", -0.6, 0.1, 4.0),
            row("up", 1.0, 0.2, 10.0),
        ];
        add_shared_variance(&mut rows, 0.05);
        let expected = [
            ("up", 0.3, 3.333333333333333, 50.625, 0.001610144355162252),
            (
                "down",
                0.244948974278318,
                -2.449489742783178,
                144.0,
                0.015505864939469,
            ),
            ("none", 0.374165738677394, 0.0, 12.098765432098768, 1.0),
        ];
        for (rank, (row, (protein, error, t, df, p))) in rows.iter().zip(expected).enumerate() {
            assert_eq!(row.protein, protein);
            assert_close(row.t_statistic, t);
            assert_close(row.p_value, p);
            assert_close(row.log_p_value.exp(), p);
            assert_close(row.adj_p_value, p * 3.0 / (rank + 1) as f64);
            let after = row.standard_error.map(|error| (error.value, error.df));
            let (value, degrees) = after.unwrap_or((f64::NAN, f64::NAN));
            assert_close(value, error);
            assert_close(degrees, df);
            assert!(row.b.is_nan());
        }
    }

    #[test]
    fn a_result_without_a_standard_error_stays() {
        let mut rows = vec![row("permuted", 1.0, 0.2, 10.0)];
        rows[0].standard_error = None;
        add_shared_variance(&mut rows, 0.05);
        assert_eq!((rows[0].p_value, rows[0].t_statistic), (0.5, 5.0));
        assert_eq!(rows[0].b, 1.0);
    }

    fn proteins() -> (Vec<String>, Vec<Vec<f64>>, Vec<f64>) {
        let rows = (0..15)
            .map(|protein| {
                let step = f64::from(protein);
                (0..6)
                    .map(|sample| {
                        let noise = ((step + 1.7) * f64::from(sample + 1) * 12.9898).sin();
                        let change = if sample < 3 { 0.1 * step } else { 0.0 };
                        10.0 + change + noise * (0.05 + 0.02 * step)
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let names = (0..15).map(|protein| format!("P{protein}")).collect();
        let counts = (0..15).map(|protein| f64::from(2 + protein % 5)).collect();
        (names, rows, counts)
    }

    /// The standard error and its degrees of freedom are those of the reported
    /// t-statistic and p-value.
    #[test]
    fn every_moderated_test_reports_its_standard_error() -> mokume_core::Result<()> {
        let (names, rows, counts) = proteins();
        let rows = rows.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let design = (0..6)
            .map(|sample| vec![f64::from(sample < 3), f64::from(sample >= 3)])
            .collect::<Vec<_>>();
        let spec = DesignContrast {
            design: &design,
            weights: &[1.0, -1.0],
            group_a: &[0, 1, 2],
            group_b: &[3, 4, 5],
            block: None,
        };
        let equal = vec![2.0; 15];
        for results in [
            limma_two_group(&names, &rows, 3, 3, 0.05, 0.0),
            deqms_two_group(&names, &rows, 3, 3, &counts, 0.05, 0.0).0,
            deqms_two_group(&names, &rows, 3, 3, &equal, 0.05, 0.0).0,
            limma_design(&names, &rows, &spec, 0.05, 0.0)?,
            deqms_design(&names, &rows, &spec, &counts, 0.05, 0.0)?.0,
        ] {
            assert_eq!(results.len(), 15);
            for row in results {
                let error = row.standard_error.unwrap_or(StandardError {
                    value: f64::NAN,
                    df: f64::NAN,
                });
                let t = row.log2_fold_change / error.value;
                assert_close(row.t_statistic, t);
                assert_close(row.p_value, 2.0 * student_t_sf(t.abs(), error.df));
            }
        }
        Ok(())
    }
}
