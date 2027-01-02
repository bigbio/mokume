use super::*;
use crate::aggregation::coisolation::{Coisolation, CoisolationBuilder};
use crate::aggregation::vref::{ProteinRows, WeightedRow};
use crate::aggregation::weights::Plexes;

mod cases {
    use super::*;

    /// Run, share of co-isolated signal and channel intensities of a row; an
    /// intensity of 0 is missing.
    type Row = (u32, f64, [f64; 4]);

    /// Runs 0 and 1 are two plexes, with samples 0 to 3 and 4 to 7.
    const ROWS: [&[Row]; 4] = [
        &[
            (0, 0.1, [40.0, 30.0, 20.0, 10.0]),
            (0, 0.3, [30.0, 30.0, 20.0, 20.0]),
            (1, 0.2, [30.0, 30.0, 20.0, 20.0]),
        ],
        &[
            (0, 0.2, [20.0, 30.0, 30.0, 20.0]),
            (1, 0.4, [25.0, 15.0, 30.0, 30.0]),
            (1, 0.1, [20.0, 20.0, 30.0, 30.0]),
        ],
        &[
            (0, 0.5, [10.0, 20.0, 30.0, 40.0]),
            (1, 0.3, [25.0, 25.0, 25.0, 25.0]),
        ],
        &[(0, 0.2, [30.0, 30.0, 40.0, 0.0])],
    ];
    const MISSING: f64 = f64::NAN;
    const PROFILES: [[f64; 8]; 4] = [
        [8.0, 7.6, 6.9, 6.1, 7.4, 7.3, 6.8, 6.7],
        [6.2, 6.9, 7.0, 6.3, 6.5, 6.1, 7.0, 7.1],
        [5.0, 6.0, 6.6, 7.0, 6.1, 6.0, 6.2, 6.1],
        [6.0, 6.1, 6.4, MISSING, MISSING, MISSING, MISSING, MISSING],
    ];

    fn study() -> Coisolation {
        study_of(&ROWS, |run| run)
    }

    /// The study of `rows`, whose runs belong to the plex that `plex` gives.
    fn study_of(rows: &[&[Row]], plex: fn(u32) -> u32) -> Coisolation {
        let proteins = (0..)
            .map(ProteinId)
            .zip(rows.iter().copied())
            .map(|(protein, rows)| {
                let mut centred = ProteinRows::default();
                for (run, _, intensities) in rows {
                    let channels = (4 * plex(*run)..)
                        .map(SampleId)
                        .zip(intensities.map(f64::log2))
                        .filter(|(_, value)| value.is_finite())
                        .collect::<Vec<_>>();
                    let count = channels.len() as f64;
                    let mean = channels.iter().map(|(_, value)| value).sum::<f64>() / count;
                    centred.push(
                        RunId(*run),
                        ScanMeasures::default(),
                        mean,
                        channels
                            .into_iter()
                            .map(|(sample, value)| (sample, value - mean)),
                    );
                }
                (protein, centred)
            })
            .collect::<Vec<_>>();
        let plexes = Plexes::new(&proteins);
        let mut errors = CoisolationBuilder::new(&plexes);
        for (((protein, centred), rows), profile) in proteins.iter().zip(rows).zip(PROFILES) {
            let weighted = centred
                .iter()
                .zip(*rows)
                .map(|(row, (_, share, _))| WeightedRow::new(row, (1.0 - share).powi(2)))
                .collect::<Vec<_>>();
            let profile = (0..)
                .map(SampleId)
                .zip(profile)
                .filter(|(_, value)| value.is_finite())
                .collect();
            errors.add(*protein, &weighted, &profile);
        }
        errors.finish()
    }

    /// The variance of `group_a` minus `group_b` over `proteins`, whose sample
    /// `lost` is missing.
    fn variance(
        proteins: &[u32],
        group_a: &[u32],
        group_b: &[u32],
        lost: Option<u32>,
    ) -> Option<f64> {
        variance_in(&study(), proteins, group_a, group_b, lost)
    }

    fn variance_in(
        study: &Coisolation,
        proteins: &[u32],
        group_a: &[u32],
        group_b: &[u32],
        lost: Option<u32>,
    ) -> Option<f64> {
        let columns = group_a.iter().chain(group_b).copied().collect::<Vec<_>>();
        let rows = proteins
            .iter()
            .map(|protein| {
                columns
                    .iter()
                    .map(|sample| {
                        if Some(*sample) == lost {
                            MISSING
                        } else {
                            PROFILES[*protein as usize][*sample as usize]
                        }
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let samples = columns.into_iter().map(SampleId).collect::<Vec<_>>();
        study.contrast_variance(
            &samples,
            group_a.len(),
            proteins
                .iter()
                .copied()
                .map(ProteinId)
                .zip(rows.iter().map(Vec::as_slice)),
        )
    }

    fn assert_variance(actual: Option<f64>, expected: f64) {
        assert!(
            actual.is_some_and(|value| (value - expected).abs() < 1e-12),
            "{actual:?} != {expected}"
        );
    }

    /// Expected values from the formula of the module, written in NumPy.
    #[test]
    fn a_contrast_within_one_plex_takes_the_mean_over_its_proteins() {
        assert_variance(variance(&[0], &[0, 1], &[2, 3], None), 0.01063397472385614);
        assert_variance(
            variance(&[0, 1, 2], &[0, 1], &[2, 3], None),
            0.07350197679561576,
        );
    }

    #[test]
    fn a_protein_without_two_values_per_group_is_not_tested() {
        assert_variance(
            variance(&[0, 1, 2, 3], &[0, 1], &[2, 3], None),
            0.07350197679561576,
        );
        assert_eq!(variance(&[3], &[0, 1], &[2, 3], None), None);
    }

    #[test]
    fn plexes_share_a_contrast_by_their_samples() {
        assert_variance(
            variance(&[0, 1, 2], &[0, 1, 4, 5], &[2, 3, 6, 7], None),
            0.02747765993963579,
        );
        assert_variance(
            variance(&[1], &[0, 1, 4, 5], &[2, 3, 6, 7], Some(3)),
            0.003971166173076095,
        );
    }

    /// The fractions of a plex are measured in one run or in several, and no row
    /// of one of these shows the last channel.
    #[test]
    fn a_run_without_a_channel_belongs_to_the_plex_that_has_it() {
        let rows: [&[Row]; 3] = [
            &[
                (0, 0.1, [40.0, 30.0, 20.0, 10.0]),
                (1, 0.3, [30.0, 30.0, 20.0, 0.0]),
            ],
            &[
                (0, 0.2, [20.0, 30.0, 30.0, 20.0]),
                (1, 0.4, [25.0, 15.0, 30.0, 0.0]),
            ],
            &[
                (0, 0.5, [10.0, 20.0, 30.0, 40.0]),
                (1, 0.3, [25.0, 25.0, 25.0, 0.0]),
            ],
        ];
        let one_run = rows.map(|rows| rows.iter().map(|row| (0, row.1, row.2)).collect::<Vec<_>>());
        let one_run = one_run.each_ref().map(Vec::as_slice);
        let contrast = |study| variance_in(&study, &[0, 1, 2], &[0, 1], &[2, 3], None);
        let expected = contrast(study_of(&one_run, |_| 0)).unwrap_or_default();
        assert!(expected > 0.0);
        assert_variance(contrast(study_of(&rows, |_| 0)), expected);
    }

    /// The mean profile of a plex comes from the rows with all its channels.
    #[test]
    fn a_plex_without_a_complete_row_does_not_lower_the_error() {
        let mut rows = ROWS;
        rows[0] = &[
            (0, 0.1, [40.0, 30.0, 20.0, 10.0]),
            (0, 0.3, [30.0, 30.0, 20.0, 20.0]),
        ];
        rows[1] = &[(0, 0.2, [20.0, 30.0, 30.0, 20.0])];
        rows[2] = &[
            (1, 0.2, [0.0, 30.0, 40.0, 30.0]),
            (1, 0.3, [30.0, 30.0, 40.0, 0.0]),
        ];
        rows[3] = &[];
        let study = study_of(&rows, |run| run);
        let contrast =
            |proteins: &[u32]| variance_in(&study, proteins, &[0, 1, 4, 5], &[2, 3, 6, 7], None);
        let of_first = contrast(&[0]).unwrap_or_default();
        assert!(of_first > 0.0);
        assert_variance(contrast(&[0, 2]), of_first / 2.0);
    }

    /// Without a sample of both groups in one plex, only the differences within
    /// each plex carry the error.
    #[test]
    fn groups_in_separate_plexes_keep_the_shift_within_each_plex() {
        assert_variance(variance(&[0], &[0, 1], &[4, 5], None), 0.006956746686579139);
    }

    /// With one sample of a group in each plex, its variance is the one between
    /// the plexes.
    #[test]
    fn groups_with_one_sample_per_plex_compare_the_plexes() {
        assert_variance(
            variance(&[0, 1, 2], &[0, 4], &[3, 7], None),
            0.06183524351665501,
        );
    }

    /// Samples that differ more within the groups than between them leave no
    /// error that their variance does not show.
    #[test]
    fn a_contrast_without_a_group_difference_has_no_error() {
        assert_eq!(variance(&[0, 1, 2], &[0, 3], &[1, 2], None), Some(0.0));
        assert_eq!(variance(&[0, 1, 2], &[0, 2], &[1, 3], None), Some(0.0));
    }

    fn matrix() -> ProteinMatrix {
        let rows = ["P0", "P1", "P2"]
            .into_iter()
            .zip(PROFILES)
            .map(|(name, profile)| {
                let values = std::array::from_fn(|sample| Some(profile[sample].exp2()));
                (name, values)
            })
            .collect::<Vec<_>>();
        batch_test_matrix(&rows).0
    }

    /// The result table of `method` for the samples 0 to 3 in `groups`, as header
    /// and rows, by protein.
    fn differential_expression(
        matrix: &ProteinMatrix,
        method: &str,
        groups: [&str; 4],
    ) -> Result<Vec<HashMap<String, String>>, Box<dyn std::error::Error>> {
        let directory = tempfile::tempdir()?;
        let output = directory.path().join("de.csv");
        let mut sheet = "source name\tcomment[data file]\tfactor value[phenotype]\n".to_owned();
        for (sample, group) in ["A-1", "A-2", "B-1", "B-2"].into_iter().zip(groups) {
            sheet.push_str(&format!("{sample}\tr.raw\tgroup{group}\n"));
        }
        let config = DifferentialExpressionConfig {
            enabled: true,
            contrasts: Some(vec!["groupA vs groupB".to_owned()]),
            method: method.to_owned(),
            output: Some(output.clone()),
            ..DifferentialExpressionConfig::default()
        };
        let sdrf = SdrfTable::from_reader(sheet.as_bytes())?;
        crate::de::run_differential_expression(matrix, Some(&sdrf), None, &config, false)?;
        let mut rows = csv::Reader::from_path(&output)?
            .deserialize()
            .collect::<Result<Vec<HashMap<String, String>>, _>>()?;
        rows.sort_by(|left, right| left["ProteinName"].cmp(&right["ProteinName"]));
        Ok(rows)
    }

    /// The groups of `a_contrast_without_a_group_difference_has_no_error`.
    #[test]
    fn a_contrast_without_an_error_keeps_its_test() -> Result<(), Box<dyn std::error::Error>> {
        let mut matrix = matrix();
        let groups = ["A", "B", "B", "A"];
        let before = differential_expression(&matrix, "limma", groups)?;
        matrix.coisolation = Some(study());
        let after = differential_expression(&matrix, "limma", groups)?;
        assert!(before.iter().all(|row| !row["B"].is_empty()));
        assert_eq!(before, after);
        Ok(())
    }

    #[test]
    fn limma_and_deqms_add_the_error_to_their_test() -> Result<(), Box<dyn std::error::Error>> {
        let mut matrix = matrix();
        let groups = ["A", "A", "B", "B"];
        for (method, statistic) in [("limma", "t_stat"), ("deqms", "sca_t"), ("proda", "t_stat")] {
            matrix.coisolation = None;
            let before = differential_expression(&matrix, method, groups)?;
            matrix.coisolation = Some(study());
            let after = differential_expression(&matrix, method, groups)?;
            assert_eq!(after.len(), 3);
            if method == "proda" {
                assert_eq!(before, after);
                continue;
            }
            for (before, after) in before.iter().zip(&after) {
                let change = before["log2FC"].parse::<f64>()?;
                let own = change / before[statistic].parse::<f64>()?;
                let expected = change / own.hypot(0.07350197679561576_f64.sqrt());
                let actual = after[statistic].parse::<f64>()?;
                assert!(
                    (actual - expected).abs() < 1e-9 * expected.abs(),
                    "{method}: {actual} != {expected}"
                );
                assert_eq!(before["log2FC"], after["log2FC"]);
                assert!(method != "limma" || after["B"].is_empty());
            }
        }
        Ok(())
    }
}
