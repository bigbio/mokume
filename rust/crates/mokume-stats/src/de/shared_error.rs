//! An error that the replicates of a contrast share, added to its t-test.

use super::correct::bh_adjust;
use super::special::norm_logsf;
use super::{DeResult, StandardError};
use std::f64::consts::LN_2;

/// From these degrees of freedom on, the variance of a protein counts as known.
const KNOWN_DF: f64 = 1e6;
/// Largest step of [`two_sided_log_pvalue`].
const MAX_STEP: f64 = 0.3;

/// Add `variance` to the squared standard error of every log2 fold change, for
/// an error that is the same in all replicates and so does not show in their
/// variance.
///
/// The variance of a protein is only known as well as its degrees of freedom
/// say, while the added one is taken as known, so their sum has no t-distribution:
/// the p-value is the mean over the variances that the moderated one allows. The
/// p-values are BH-adjusted and the rows sorted again; the caller classifies
/// them. limma's `b` has no counterpart with such an error and becomes NaN. A
/// result without a `standard_error` stays as it is, and the others lose theirs.
pub fn add_shared_variance(results: &mut [DeResult], variance: f64) {
    let mut tested = results
        .iter_mut()
        .filter_map(|row| row.standard_error.take().map(|error| (row, error)))
        .map(|(row, own)| {
            row.t_statistic = row.log2_fold_change / own.value.hypot(variance.sqrt());
            row.log_p_value = two_sided_log_pvalue(row.log2_fold_change, own, variance);
            row.p_value = row.log_p_value.exp();
            row.b = f64::NAN;
            row
        })
        .collect::<Vec<_>>();
    let p_values = tested.iter().map(|row| row.p_value).collect::<Vec<_>>();
    for (row, adjusted) in tested.iter_mut().zip(bh_adjust(&p_values)) {
        row.adj_p_value = adjusted;
    }
    results.sort_by(|left, right| left.adj_p_value.total_cmp(&right.adj_p_value));
}

/// Log of the two-sided p-value of `change`, whose error is normal with the
/// variance `own + variance`.
///
/// Given the moderated variance `s^2` with `d` degrees of freedom, the variance of
/// the protein is `s^2 * d / chi^2_d` (Smyth, Stat Appl Genet Mol Biol 3:3, 2004,
/// doi:10.2202/1544-6115.1027). With `chi^2_d = d * exp(x)` the normal tail is
/// averaged over `x` by the trapezoidal rule. Without an added variance this is
/// the t-test. The range covers the density of `x` around 0 and the product with
/// the tail, which lies highest between 0 and `-ln(1 + t^2 / d)`.
fn two_sided_log_pvalue(change: f64, own: StandardError, variance: f64) -> f64 {
    let own_variance = own.value * own.value;
    let tail = |variance: f64| LN_2 + norm_logsf(change.abs() / variance.sqrt());
    if own_variance == 0.0 || own.df >= KNOWN_DF {
        return tail(own_variance + variance);
    }
    let width = (2.0 / own.df).sqrt();
    let peak = (change * change / (own_variance * own.df)).ln_1p();
    let start = -peak - 10.0 * width - 36.0 * width * width;
    let end = (10.0 * width).min(5.0);
    let steps = ((end - start) / (0.5 * width).min(MAX_STEP)).ceil();
    let terms = (0..=steps as usize)
        .map(|step| {
            let x = start + (end - start) * step as f64 / steps;
            let density = 0.5 * own.df * (x - x.exp());
            (
                density,
                density + tail(own_variance * (-x).exp() + variance),
            )
        })
        .collect::<Vec<_>>();
    log_sum(terms.iter().map(|term| term.1)) - log_sum(terms.iter().map(|term| term.0))
}

/// Log of the sum of the exponentials of `logs`.
fn log_sum(logs: impl Iterator<Item = f64> + Clone) -> f64 {
    let largest = logs.clone().fold(f64::NEG_INFINITY, f64::max);
    largest + logs.map(|log| (log - largest).exp()).sum::<f64>().ln()
}

#[cfg(test)]
mod tests {
    use super::{add_shared_variance, two_sided_log_pvalue};
    use crate::de::student_t::{student_t_sf, student_t_two_sided_log_pvalue};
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

    /// p-values of the sum of a t-distributed and a normal error, integrated with
    /// SciPy.
    #[test]
    fn the_shared_variance_enters_the_test() {
        let mut rows = vec![
            row("none", 0.0, 0.3, 5.0),
            row("down", -0.6, 0.1, 4.0),
            row("up", 1.0, 0.2, 10.0),
        ];
        add_shared_variance(&mut rows, 0.05);
        let expected = [
            ("up", 3.333333333333333, 0.0027239403852538395),
            ("down", -2.449489742783178, 0.024705406145869864),
            ("none", 0.0, 1.0),
        ];
        for (rank, (row, (protein, t, p))) in rows.iter().zip(expected).enumerate() {
            assert_eq!(row.protein, protein);
            assert_close(row.t_statistic, t);
            assert_close(row.p_value, p);
            assert_close(row.log_p_value.exp(), p);
            assert_close(row.adj_p_value, p * 3.0 / (rank + 1) as f64);
            assert!(row.b.is_nan() && row.standard_error.is_none());
        }
    }

    #[test]
    fn small_p_values_and_extreme_degrees_of_freedom_hold() {
        for (change, value, df, variance, p) in [
            (3.0, 0.1, 30.0, 0.0004, 6.374257668285513e-24),
            (5.0, 0.1, 8.0, 0.25, 4.222408550892769e-11),
            (0.8, 0.05, 1.5, 0.01, 0.01211056030869364),
            (6.0, 0.1, 200.0, 0.2, 4.114486090214793e-39),
            (0.4, 0.1, 30_000.0, 0.002, 0.00026105450815313094),
        ] {
            let log_p = two_sided_log_pvalue(change, StandardError { value, df }, variance);
            let ratio = log_p.exp() / p;
            assert!((ratio - 1.0).abs() < 1e-9, "{change}: {ratio}");
        }
        for own in [
            StandardError {
                value: 0.6,
                df: f64::INFINITY,
            },
            StandardError {
                value: 0.0,
                df: 4.0,
            },
        ] {
            let sigma = own.value.hypot(0.8);
            let log_p = two_sided_log_pvalue(1.96 * sigma, own, 0.64);
            assert_close(log_p.exp(), 0.04999579029644087);
        }
    }

    #[test]
    fn without_a_shared_variance_the_p_values_stay() {
        for (t, df) in [(5.0, 10.0), (0.3, 3.0), (30.0, 300.0), (40.0, 6.0)] {
            let own = StandardError { value: 0.1, df };
            let log_p = two_sided_log_pvalue(0.1 * t, own, 0.0);
            assert_close(log_p, student_t_two_sided_log_pvalue(t, df));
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
