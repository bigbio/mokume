//! DEqMS count-aware moderated t-test for an unpaired two-group design.
//!
//! Count variance moderation follows DEqMS::spectraCounteBayes(fit.method="loess"):
//! R Gaussian degree-2 LOESS (span .75, interpolated surface), prior-df grid,
//! posterior variance and two-sided Student-t probabilities. Mokume applies BH
//! to the count-moderated p-values. Positive varying counts exercise DEqMS;
//! constant counts retain the existing explicitly documented limma fallback.

#[path = "deqms_loess.rs"]
mod loess;
#[path = "deqms_weighted.rs"]
mod weighted;

use mokume_core::Result;

use super::correct::bh_adjust;
use super::limma::{LimmaModeration, run_limma_moderation};
use super::limma_design::{DesignContrast, reportable, run_design_moderation};
use super::special::{digamma, trigamma};
use super::student_t::{student_t_sf, student_t_two_sided_log_pvalue};
use super::{DeResult, StandardError, classify};

pub use weighted::{PrecisionRows, deqms_two_group_weighted};

/// Why DEqMS reported the plain limma eBayes statistics for a whole contrast
/// instead of the count-moderated ones.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeqmsFallback {
    /// Fewer than four proteins have a finite variance, count and df.
    TooFewProteins,
    /// The counts do not vary.
    EqualCounts,
    /// The LOESS count trend is not finite.
    TrendNotFinite,
}

impl std::fmt::Display for DeqmsFallback {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::TooFewProteins => "fewer than four proteins have a usable count and variance",
            Self::EqualCounts => "the peptide counts do not vary",
            Self::TrendNotFinite => "the count-variance trend could not be fitted",
        })
    }
}

/// Minimum number of valid (finite `log_var`, `x`, `df`) proteins required for
/// the quadratic count path (floor(.75*n) must contain at least three points).
const MIN_VALID_POINTS: usize = 4;

/// Minimum spread of `log2(counts)` over the valid points for the count path;
/// below this all counts are effectively identical and the method falls back to
/// plain eBayes.
const MIN_COUNT_SPREAD: f64 = 1e-10;

/// Two-group DEqMS differential expression.
///
/// `proteins[i]` labels `rows[i]`; each row holds log2 intensities with the
/// first `n_a` columns in condition A and the next `n_b` in condition B.
/// `counts[i]` is the peptide or spectrum count for `rows[i]`. Equal counts
/// trigger the plain eBayes fallback. Returns one [`DeResult`] per testable
/// protein, sorted by ascending BH-adjusted p-value, and the reason the whole
/// contrast fell back to the limma statistics, if it did. The count-moderated
/// results carry `sca_t`, `sca_pvalue` and its BH adjustment.
pub fn deqms_two_group(
    proteins: &[String],
    rows: &[&[f64]],
    n_a: usize,
    n_b: usize,
    counts: &[f64],
    fdr_threshold: f64,
    log2fc_threshold: f64,
) -> (Vec<DeResult>, Option<DeqmsFallback>) {
    let (moderations, df_prior) = run_limma_moderation(rows, n_a, n_b);
    if moderations.is_empty() {
        return (Vec::new(), None);
    }

    // Align counts to the kept proteins by original row index (defaulting to 1,
    // matching `_build_count_vector`'s default fill).
    let kept_counts = aligned_counts(&moderations, counts);
    let (stats, fallback) = spectra_count_ebayes(&moderations, &kept_counts, df_prior);
    let results = deqms_results(
        proteins,
        moderations.into_iter().zip(stats),
        fdr_threshold,
        log2fc_threshold,
    );
    (results, fallback)
}

/// DEqMS for one contrast of a fixed-effects design (see [`limma_design`]).
///
/// `counts[i]` is aligned to `rows[i]`. As in DEqMS, the count-variance trend
/// and the prior df use the proteins with positive residual df; the reported
/// proteins follow [`limma_design`]. Also returns the fallback reason, as
/// [`deqms_two_group`] does.
///
/// [`limma_design`]: super::limma_design
pub fn deqms_design(
    proteins: &[String],
    rows: &[&[f64]],
    spec: &DesignContrast<'_>,
    counts: &[f64],
    fdr_threshold: f64,
    log2fc_threshold: f64,
) -> Result<(Vec<DeResult>, Option<DeqmsFallback>)> {
    let (moderations, df_prior) = run_design_moderation(rows, spec)?;
    let fitted = moderations
        .into_iter()
        .filter(|(_, fit)| fit.df_residual > 0.0)
        .collect::<Vec<_>>();
    let kept_counts = aligned_counts(&fitted, counts);
    let (stats, fallback) = spectra_count_ebayes(&fitted, &kept_counts, df_prior);
    let results = deqms_results(
        proteins,
        fitted
            .into_iter()
            .zip(stats)
            .filter(|((_, fit), stat)| reportable(fit) && stat.sca_pvalue.is_finite()),
        fdr_threshold,
        log2fc_threshold,
    );
    Ok((results, fallback))
}

fn aligned_counts(moderations: &[(usize, LimmaModeration)], counts: &[f64]) -> Vec<f64> {
    moderations
        .iter()
        .map(|(index, _)| counts.get(*index).copied().unwrap_or(1.0))
        .collect()
}

/// BH-adjust the count-moderated p-values and build the sorted result rows.
fn deqms_results(
    proteins: &[String],
    rows: impl Iterator<Item = ((usize, LimmaModeration), ScaStat)>,
    fdr_threshold: f64,
    log2fc_threshold: f64,
) -> Vec<DeResult> {
    let rows = rows.collect::<Vec<_>>();
    let p_values = rows
        .iter()
        .map(|(_, stat)| stat.sca_pvalue)
        .collect::<Vec<_>>();
    let adjusted = bh_adjust(&p_values);

    let mut results = rows
        .iter()
        .zip(adjusted)
        .filter_map(|(((index, moderation), stat), adj_p_value)| {
            let protein = proteins.get(*index)?.clone();
            let significance = classify(
                adj_p_value,
                moderation.log2_fold_change,
                fdr_threshold,
                log2fc_threshold,
            );
            Some(DeResult {
                protein,
                log2_fold_change: moderation.log2_fold_change,
                p_value: stat.sca_pvalue,
                log_p_value: stat.log_pvalue,
                adj_p_value,
                t_statistic: stat.sca_t,
                // DEqMS emits no AveExpr/B columns, so these limma-only quirks
                // are filled with NaN/0.0 and must not be written for deqms.
                ave_expr: f64::NAN,
                b: 0.0,
                mean_a: moderation.mean_a,
                mean_b: moderation.mean_b,
                n_a: moderation.count_a,
                n_b: moderation.count_b,
                standard_error: Some(stat.standard_error),
                significance,
            })
        })
        .collect::<Vec<_>>();

    results.sort_by(|left, right| left.adj_p_value.total_cmp(&right.adj_p_value));
    results
}

/// One protein's spectraCounteBayes output: the count-moderated t-statistic and
/// its two-sided p-value.
struct ScaStat {
    sca_t: f64,
    sca_pvalue: f64,
    log_pvalue: f64,
    standard_error: StandardError,
}

struct SpectraInputs {
    sigma2: Vec<f64>,
    log_var: Vec<f64>,
    df: Vec<f64>,
    df_valid: Vec<f64>,
    x: Vec<f64>,
    valid: Vec<bool>,
}

/// Apply spectra-count empirical-Bayes moderation to the retained limma fits.
/// Use the standard eBayes statistics, and say why, when the count trend cannot
/// be fitted.
fn spectra_count_ebayes(
    moderations: &[(usize, LimmaModeration)],
    counts: &[f64],
    df_prior: f64,
) -> (Vec<ScaStat>, Option<DeqmsFallback>) {
    let fall_back = |reason| (fallback(moderations, df_prior), Some(reason));
    let n_genes = moderations.len();
    let inputs = spectra_inputs(moderations, counts);
    let valid_count = inputs.valid.iter().filter(|flag| **flag).count();
    if valid_count < MIN_VALID_POINTS {
        return fall_back(DeqmsFallback::TooFewProteins);
    }
    let x_valid = (0..n_genes)
        .filter(|i| inputs.valid[*i])
        .map(|i| inputs.x[i])
        .collect::<Vec<_>>();
    if ptp(&x_valid) < MIN_COUNT_SPREAD {
        return fall_back(DeqmsFallback::EqualCounts);
    }

    let y_pred = loess::predict(&inputs.log_var, &inputs.x, &inputs.valid);
    if inputs
        .valid
        .iter()
        .zip(&y_pred)
        .any(|(valid, prediction)| *valid && !prediction.is_finite())
    {
        return fall_back(DeqmsFallback::TrendNotFinite);
    }
    let (egpred, d0) = count_prior(&inputs, &y_pred);
    (moderated_sca_stats(moderations, &inputs, &egpred, d0), None)
}

fn spectra_inputs(moderations: &[(usize, LimmaModeration)], counts: &[f64]) -> SpectraInputs {
    let n_genes = moderations.len();
    let sigma2 = moderations
        .iter()
        .map(|(_, fit)| fit.sigma * fit.sigma)
        .collect::<Vec<_>>();
    let log_var = sigma2.iter().map(|value| value.ln()).collect::<Vec<_>>();
    let df = moderations
        .iter()
        .map(|(_, fit)| fit.df_residual)
        .collect::<Vec<_>>();
    let df_valid = df
        .iter()
        .map(|value| if *value == 0.0 { f64::NAN } else { *value })
        .collect::<Vec<_>>();

    // If the minimum count is zero, add one to every count before taking log2.
    let min_count = counts
        .iter()
        .copied()
        .filter(|value| !value.is_nan())
        .fold(f64::INFINITY, f64::min);
    let counts_f = counts
        .iter()
        .map(|value| {
            if min_count == 0.0 {
                value + 1.0
            } else {
                *value
            }
        })
        .collect::<Vec<_>>();
    let x = counts_f
        .iter()
        .map(|value| value.log2())
        .collect::<Vec<_>>();
    let valid = (0..n_genes)
        .map(|i| log_var[i].is_finite() && x[i].is_finite() && df_valid[i].is_finite())
        .collect::<Vec<_>>();
    SpectraInputs {
        sigma2,
        log_var,
        df,
        df_valid,
        x,
        valid,
    }
}

fn count_prior(inputs: &SpectraInputs, y_pred: &[f64]) -> (Vec<f64>, f64) {
    let mut myfct_sum = 0.0;
    let mut myfct_count = 0usize;
    let mut egpred = vec![f64::NAN; inputs.df.len()];
    for i in 0..inputs.df.len() {
        if !inputs.df_valid[i].is_finite() || !y_pred[i].is_finite() {
            continue;
        }
        let half_df = inputs.df_valid[i] / 2.0;
        let shift = -digamma(half_df) + (half_df).ln();
        let eg_i = inputs.log_var[i] + shift;
        let egpred_i = y_pred[i] + shift;
        egpred[i] = egpred_i;
        let residual = eg_i - egpred_i;
        let myfct_i = residual * residual - trigamma(half_df);
        if myfct_i.is_finite() {
            myfct_sum += myfct_i;
            myfct_count += 1;
        }
    }
    let mean_myfct = if myfct_count > 0 {
        myfct_sum / myfct_count as f64
    } else {
        f64::NAN
    };
    (egpred, grid_search_d0(mean_myfct, inputs.df.len()))
}

fn moderated_sca_stats(
    moderations: &[(usize, LimmaModeration)],
    inputs: &SpectraInputs,
    egpred: &[f64],
    d0: f64,
) -> Vec<ScaStat> {
    let half_d0 = d0 / 2.0;
    let d0_shift = digamma(half_d0) - half_d0.ln();
    moderations
        .iter()
        .enumerate()
        .map(|(i, (_, fit))| {
            let s02 = (egpred[i] + d0_shift).exp();
            let post_var = (d0 * s02 + inputs.df[i] * inputs.sigma2[i]) / (d0 + inputs.df[i]);
            let post_df = d0 + inputs.df[i];
            let standard_error = fit.stdev_unscaled * post_var.sqrt();
            let sca_t = fit.log2_fold_change / standard_error;
            let sca_pvalue = 2.0 * student_t_sf(sca_t.abs(), post_df);
            let log_pvalue = student_t_two_sided_log_pvalue(sca_t, post_df);
            ScaStat {
                sca_t,
                sca_pvalue,
                log_pvalue,
                standard_error: StandardError {
                    value: standard_error,
                    df: post_df,
                },
            }
        })
        .collect()
}

/// The standard-eBayes fallback: `sca_t = t_stat`,
/// `sca_pvalue = p_value`. Used when too few valid points or all-equal counts.
fn fallback(moderations: &[(usize, LimmaModeration)], df_prior: f64) -> Vec<ScaStat> {
    let df_pooled = moderations
        .iter()
        .map(|(_, fit)| fit.df_residual)
        .sum::<f64>();
    moderations
        .iter()
        .map(|(_, fit)| ScaStat {
            sca_t: fit.t_statistic,
            sca_pvalue: fit.p_value,
            log_pvalue: student_t_two_sided_log_pvalue(
                fit.t_statistic,
                (fit.df_residual + df_prior).min(df_pooled),
            ),
            standard_error: fit.standard_error,
        })
        .collect()
}

/// Peak-to-peak (`np.ptp`) of a slice: max minus min, or 0 when empty.
fn ptp(values: &[f64]) -> f64 {
    let mut min = f64::INFINITY;
    let mut max = f64::NEG_INFINITY;
    for value in values {
        if *value < min {
            min = *value;
        }
        if *value > max {
            max = *value;
        }
    }
    if min.is_finite() && max.is_finite() {
        max - min
    } else {
        0.0
    }
}

/// Grid search for the prior degrees of freedom `d0`.
/// Scans `test_d0 = i/10` for `i` in `1..=n_genes*10`, tracking the `test_d0`
/// whose `trigamma(test_d0/2)` is closest to `mean_myfct`, with the same
/// early break: stop once the previous-previous diff is below the previous diff
/// (after at least two steps). Defaults to `0.1` when no step improves.
fn grid_search_d0(mean_myfct: f64, n_genes: usize) -> f64 {
    let max_iter = n_genes * 10;
    let mut best_d0 = 0.1;
    let mut best_diff = f64::INFINITY;
    let mut prev_prev = f64::INFINITY;
    let mut prev = f64::INFINITY;
    for i in 1..=max_iter {
        let test_d0 = i as f64 / 10.0;
        let diff = (mean_myfct - trigamma(test_d0 / 2.0)).abs();
        if diff < best_diff {
            best_diff = diff;
            best_d0 = test_d0;
        }
        if i > 2 && prev_prev < prev {
            break;
        }
        prev_prev = prev;
        prev = diff;
    }
    best_d0
}

#[cfg(test)]
mod tests {
    use super::{DeqmsFallback, deqms_two_group};
    use crate::de::{
        DEFAULT_FDR_THRESHOLD, DEFAULT_LOG2FC_THRESHOLD, Significance, limma_two_group,
    };

    // Fifteen-protein, 3-vs-3 log2 fixture used to capture the reference
    // count trend from the former Python implementation.
    fn fixture_rows() -> Vec<Vec<f64>> {
        vec![
            vec![10.00, 10.20, 9.80, 12.00, 12.10, 11.90],
            vec![15.00, 15.10, 14.90, 13.00, 13.20, 12.80],
            vec![8.00, 8.10, 7.90, 8.05, 7.95, 8.00],
            vec![20.00, 22.00, 18.00, 21.00, 19.00, 23.00],
            vec![5.00, 5.01, 4.99, 6.00, 6.01, 5.99],
            vec![9.00, 9.50, 8.50, 9.20, 10.50, 7.50],
            vec![11.00, 11.30, 10.70, 12.50, 12.80, 12.20],
            vec![3.00, 3.20, 2.80, 4.00, 3.90, 4.20],
            vec![7.00, 7.05, 6.95, 7.50, 7.55, 7.45],
            vec![13.00, 13.40, 12.60, 11.00, 11.20, 10.80],
            vec![6.00, 6.30, 5.70, 6.10, 6.40, 5.80],
            vec![18.00, 18.20, 17.80, 16.00, 16.30, 15.70],
            vec![4.00, 4.40, 3.60, 5.00, 5.30, 4.70],
            vec![9.50, 9.70, 9.30, 9.55, 9.45, 9.60],
            vec![12.00, 12.50, 11.50, 14.00, 14.30, 13.70],
        ]
    }

    fn fixture_proteins() -> Vec<String> {
        (0..15).map(|i| format!("P{i:02}")).collect()
    }

    fn fixture_counts() -> Vec<f64> {
        vec![
            1.0, 2.0, 3.0, 5.0, 8.0, 13.0, 21.0, 4.0, 7.0, 11.0, 6.0, 9.0, 15.0, 2.0, 18.0,
        ]
    }

    #[test]
    fn tied_counts_fall_back_to_finite_ebayes() {
        let rows = fixture_rows();
        let refs = rows.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let proteins = fixture_proteins();
        let counts = (0..rows.len())
            .map(|i| if i < 13 { 1.0 } else { i as f64 })
            .collect::<Vec<_>>();
        let (result, fallback) = deqms_two_group(&proteins, &refs, 3, 3, &counts, 0.05, 0.5);
        assert_eq!(fallback, Some(DeqmsFallback::TrendNotFinite));
        let plain = limma_two_group(&proteins, &refs, 3, 3, 0.05, 0.5);
        assert_eq!(result.len(), rows.len());
        for row in result {
            let Some(expected) = plain.iter().find(|other| other.protein == row.protein) else {
                panic!("missing protein {}", row.protein);
            };
            assert!(row.p_value.is_finite());
            assert_eq!(row.p_value, expected.p_value);
        }
    }

    // Non-vacuity guard: the oracle sca_t must differ materially from plain limma
    // t on the SAME matrix, proving the spectraCounteBayes count path is
    // exercised (not silently equal to eBayes). The largest divergence in the
    // frozen reference is on P04 (|sca_t - limma_t| ~= 6.85).
    #[test]
    fn deqms_oracle_differs_from_plain_limma() {
        let rows = fixture_rows();
        let refs = rows.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let proteins = fixture_proteins();
        let counts = fixture_counts();

        let (deqms, fallback) = deqms_two_group(
            &proteins,
            &refs,
            3,
            3,
            &counts,
            DEFAULT_FDR_THRESHOLD,
            DEFAULT_LOG2FC_THRESHOLD,
        );
        assert_eq!(fallback, None);
        let limma = limma_two_group(
            &proteins,
            &refs,
            3,
            3,
            DEFAULT_FDR_THRESHOLD,
            DEFAULT_LOG2FC_THRESHOLD,
        );

        let mut max_diff = 0.0_f64;
        for d in &deqms {
            let Some(l) = limma.iter().find(|r| r.protein == d.protein) else {
                panic!("{} missing from limma results", d.protein);
            };
            max_diff = max_diff.max((d.t_statistic - l.t_statistic).abs());
        }
        // The frozen reference gives a maximum difference of about 6.85 (P04).
        assert!(
            max_diff > 5.0,
            "deqms vs limma max |t| divergence too small ({max_diff}); count path not exercised"
        );
    }

    // Fallback proof: all-equal counts make `ptp(log2 counts) < 1e-10`, so DEqMS
    // falls back to plain eBayes and is cell-exact (1e-9) against limma_two_group
    // on the same matrix.
    #[test]
    fn deqms_all_equal_counts_falls_back_to_ebayes() {
        let rows = fixture_rows();
        let refs = rows.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let proteins = fixture_proteins();
        let counts = vec![1.0; rows.len()];

        let (deqms, fallback) = deqms_two_group(
            &proteins,
            &refs,
            3,
            3,
            &counts,
            DEFAULT_FDR_THRESHOLD,
            DEFAULT_LOG2FC_THRESHOLD,
        );
        assert_eq!(fallback, Some(DeqmsFallback::EqualCounts));
        let limma = limma_two_group(
            &proteins,
            &refs,
            3,
            3,
            DEFAULT_FDR_THRESHOLD,
            DEFAULT_LOG2FC_THRESHOLD,
        );
        assert_eq!(deqms.len(), limma.len());

        for d in &deqms {
            let Some(l) = limma.iter().find(|r| r.protein == d.protein) else {
                panic!("{} missing from limma results", d.protein);
            };
            assert!(
                (d.log2_fold_change - l.log2_fold_change).abs() <= 1e-9,
                "{} log2FC deqms={} limma={}",
                d.protein,
                d.log2_fold_change,
                l.log2_fold_change
            );
            assert!(
                (d.t_statistic - l.t_statistic).abs() <= 1e-9,
                "{} t deqms={} limma={}",
                d.protein,
                d.t_statistic,
                l.t_statistic
            );
            assert!(
                (d.p_value - l.p_value).abs() <= 1e-9,
                "{} pvalue deqms={} limma={}",
                d.protein,
                d.p_value,
                l.p_value
            );
            assert!(
                (d.adj_p_value - l.adj_p_value).abs() <= 1e-9,
                "{} adj_pvalue deqms={} limma={}",
                d.protein,
                d.adj_p_value,
                l.adj_p_value
            );
            assert_eq!(
                d.significance, l.significance,
                "{} significance deqms vs limma mismatch",
                d.protein
            );
        }

        // Sanity: the fallback still produces a non-trivial significance call.
        assert!(
            deqms
                .iter()
                .any(|r| r.significance != Significance::Unchanged)
        );
    }
}

#[cfg(test)]
#[path = "deqms_official_tests.rs"]
mod official_tests;
