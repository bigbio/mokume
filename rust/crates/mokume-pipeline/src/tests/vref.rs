use super::*;
use crate::aggregation::vref::{ProteinRows, WeightedRow, interpolated_median, protein_profile};
use crate::aggregation::weights::Plexes;
use crate::aggregation::{AggregationMeasurement, VrefMedianAggregation};

mod cases {
    use super::*;

    /// Feed `rows` (row id, protein, one intensity per sample; 0 = missing)
    /// and finalize over every cell.
    fn aggregate(rows: &[(u64, u32, &[f64])]) -> mokume_core::Result<HashMap<CellKey, f64>> {
        let mut aggregation = VrefMedianAggregation::default();
        let mut allowed = HashSet::new();
        for &(row, protein, intensities) in rows {
            for (sample, &intensity) in intensities.iter().enumerate() {
                let protein = ProteinId(protein);
                let sample = SampleId(u32::try_from(sample).unwrap_or(u32::MAX));
                allowed.insert(CellKey { protein, sample });
                aggregation.push(AggregationMeasurement {
                    protein,
                    ..channel(row, sample.0, 0, intensity)
                });
            }
        }
        Ok(aggregation.finalize(&allowed)?.0)
    }

    fn cell(values: &HashMap<CellKey, f64>, protein: u32, sample: u32) -> Option<f64> {
        values
            .get(&CellKey {
                protein: ProteinId(protein),
                sample: SampleId(sample),
            })
            .copied()
    }

    #[test]
    fn median_follows_concordant_features_not_the_brightest() -> mokume_core::Result<()> {
        let values = aggregate(&[
            (1, 0, &[100.0, 100.0, 200.0, 200.0]),
            (2, 0, &[10.0, 10.0, 20.0, 20.0]),
            (3, 0, &[100_000.0, 100_000.0, 50_000.0, 50_000.0]),
        ])?;
        for (sample, expected) in [(0, 100.0), (1, 100.0), (2, 200.0), (3, 200.0)] {
            let actual = cell(&values, 0, sample).unwrap_or(f64::NAN);
            assert!((actual - expected).abs() < 1e-9, "{sample}: {actual}");
        }
        Ok(())
    }

    #[test]
    fn a_missing_channel_does_not_shift_its_row() -> mokume_core::Result<()> {
        let values = aggregate(&[
            (1, 0, &[64.0, 64.0, 128.0, 128.0]),
            (2, 0, &[32.0, 0.0, 64.0, 64.0]),
        ])?;
        // Both rows double from samples 0 and 1 to samples 2 and 3; the level is
        // the geometric mean of the two rows.
        for (sample, log2) in [(0, 5.5), (1, 5.5), (2, 6.5), (3, 6.5)] {
            assert_close(
                cell(&values, 0, sample).unwrap_or(f64::NAN),
                f64::exp2(log2),
            );
        }
        Ok(())
    }

    #[test]
    fn a_nearly_empty_channel_does_not_shift_its_row() -> mokume_core::Result<()> {
        let values = aggregate(&[
            (1, 0, &[1.0, 256.0, 256.0, 256.0, 1024.0]),
            (2, 0, &[0.0, 256.0, 256.0, 256.0, 0.0]),
            (3, 0, &[0.0, 256.0, 256.0, 256.0, 0.0]),
        ])?;
        for (sample, expected) in [(0, 1.0), (1, 256.0), (3, 256.0), (4, 1024.0)] {
            assert_close(cell(&values, 0, sample).unwrap_or(f64::NAN), expected);
        }
        Ok(())
    }

    #[test]
    fn a_channel_that_one_row_observes_does_not_hold_its_offset() -> mokume_core::Result<()> {
        let values = aggregate(&[
            (1, 0, &[64.0, 64.0, 128.0, 128.0, 128.0]),
            (2, 0, &[32.0, 32.0, 0.0, 0.0, 0.0]),
            (3, 0, &[32.0, 32.0, 0.0, 0.0, 0.0]),
        ])?;
        let value = |sample| cell(&values, 0, sample).unwrap_or(f64::NAN);
        for (sample, change) in [(1, 1.0), (2, 2.0), (3, 2.0), (4, 2.0)] {
            assert_close(value(sample) / value(0), change);
        }
        Ok(())
    }

    #[test]
    fn rows_without_a_common_sample_keep_their_ratios() -> mokume_core::Result<()> {
        let values = aggregate(&[
            (1, 0, &[64.0, 128.0, 0.0, 0.0]),
            (2, 0, &[0.0, 0.0, 30.0, 90.0]),
        ])?;
        let value = |sample| cell(&values, 0, sample).unwrap_or(f64::NAN);
        assert_close(value(1) / value(0), 2.0);
        assert_close(value(3) / value(2), 3.0);
        Ok(())
    }

    #[test]
    fn single_feature_protein_keeps_its_intensities() -> mokume_core::Result<()> {
        let values = aggregate(&[(7, 3, &[50.0, 100.0, 200.0, 400.0])])?;
        for (sample, expected) in [(0, 50.0), (1, 100.0), (2, 200.0), (3, 400.0)] {
            let actual = cell(&values, 3, sample).unwrap_or(f64::NAN);
            assert!((actual - expected).abs() < 1e-9, "{sample}: {actual}");
        }
        Ok(())
    }

    #[test]
    fn rows_with_one_channel_carry_no_ratio() -> mokume_core::Result<()> {
        let values = aggregate(&[(1, 0, &[100.0, 200.0]), (2, 1, &[0.0, 300.0])])?;
        assert!(cell(&values, 0, 0).is_some());
        assert_eq!(cell(&values, 1, 1), None);
        // Input with no multiplexed row at all is rejected.
        assert!(aggregate(&[(1, 0, &[100.0]), (2, 0, &[0.0, 50.0])]).is_err());
        Ok(())
    }

    fn channel(
        row: u64,
        sample: u32,
        canonical: u32,
        intensity: f64,
    ) -> AggregationMeasurement<'static> {
        AggregationMeasurement {
            protein: ProteinId(0),
            sample: SampleId(sample),
            peptide: PeptideId(canonical),
            canonical: PeptideId(canonical),
            species: PeptideId(canonical),
            intensity,
            ion_name: "",
            sample_name: "",
            data_file: "",
            label: None,
            transferred: false,
            replicate: None,
            row,
            run: RunId(0),
            measures: ScanMeasures::default(),
        }
    }

    #[test]
    fn channels_of_one_sample_are_averaged() -> mokume_core::Result<()> {
        let mut aggregation = VrefMedianAggregation::default();
        // Sample 0 has two channels: all three enter the row mean (log2 200)
        // and sample 0 takes the mean of its two centred values.
        for (sample, intensity) in [(0, 100.0), (0, 400.0), (1, 200.0)] {
            aggregation.push(channel(1, sample, 0, intensity));
        }
        let allowed = (0..2)
            .map(|sample| CellKey {
                protein: ProteinId(0),
                sample: SampleId(sample),
            })
            .collect();
        let (values, _) = aggregation.finalize(&allowed)?;
        for sample in 0..2 {
            let actual = cell(&values, 0, sample).unwrap_or(f64::NAN);
            assert!((actual - 200.0).abs() < 1e-9, "{sample}: {actual}");
        }
        Ok(())
    }

    #[test]
    fn only_centred_rows_count_their_peptides() {
        let mut aggregation = VrefMedianAggregation::default();
        // Peptide 1 is centred over samples 0 and 1. Peptide 2's row observes
        // sample 0 alone, twice, and carries no ratio.
        for (row, sample, canonical, intensity) in [
            (1, 0, 1, 100.0),
            (1, 1, 1, 200.0),
            (2, 0, 2, 300.0),
            (2, 0, 2, 50.0),
        ] {
            aggregation.push(channel(row, sample, canonical, intensity));
        }
        let peptides = aggregation.take_peptides();
        assert_eq!(peptides.len(), 2);
        for sample in 0..2 {
            let key = CellKey {
                protein: ProteinId(0),
                sample: SampleId(sample),
            };
            assert_eq!(peptides.get(&key), Some(&HashSet::from([PeptideId(1)])));
        }
    }

    #[test]
    fn cells_outside_the_unique_peptide_gate_are_dropped() -> mokume_core::Result<()> {
        let mut aggregation = VrefMedianAggregation::default();
        for (sample, intensity) in [(0, 100.0), (1, 200.0)] {
            aggregation.push(channel(1, sample, 0, intensity));
        }
        let allowed = HashSet::from([CellKey {
            protein: ProteinId(0),
            sample: SampleId(1),
        }]);
        let (values, _) = aggregation.finalize(&allowed)?;
        assert_eq!(values.len(), 1);
        assert!(cell(&values, 0, 1).is_some_and(|value| (value - 200.0).abs() < 1e-9));
        Ok(())
    }

    /// Channel profiles of two proteins with opposite changes; their mean is
    /// the profile that co-isolated peptides add.
    const PROFILES: [[f64; 4]; 2] = [[0.1, 0.1, 0.4, 0.4], [0.4, 0.4, 0.1, 0.1]];

    /// The rows of each protein in one run: the share of their signal that
    /// co-isolated peptides add, and their measures.
    type Mixtures<'a> = &'a [(f64, ScanMeasures)];

    /// A study of the two proteins of [`PROFILES`] in one plex.
    fn study(runs: &[Mixtures<'_>]) -> mokume_core::Result<HashMap<CellKey, f64>> {
        let mut aggregation = VrefMedianAggregation::default();
        let mut allowed = HashSet::new();
        let mut row = 0;
        for (protein, profile) in (0..).map(ProteinId).zip(PROFILES) {
            for (run, &rows) in (0..).map(RunId).zip(runs) {
                for &(share, measures) in rows {
                    row += 1;
                    for (sample, own) in (0..).zip(profile) {
                        let intensity = 1000.0 * ((1.0 - share) * own + share * 0.25);
                        aggregation.push(AggregationMeasurement {
                            protein,
                            run,
                            measures,
                            ..channel(row, sample, 0, intensity)
                        });
                        allowed.insert(CellKey {
                            protein,
                            sample: SampleId(sample),
                        });
                    }
                }
            }
        }
        Ok(aggregation.finalize(&allowed)?.0)
    }

    fn mixed(rows: Mixtures<'_>) -> mokume_core::Result<HashMap<CellKey, f64>> {
        study(&[rows])
    }

    /// Protein 0's ratio of sample 2 to sample 0, 4 without co-isolation.
    fn ratio(values: &HashMap<CellKey, f64>) -> f64 {
        let value = |sample| cell(values, 0, sample).unwrap_or(f64::NAN);
        value(2) / value(0)
    }

    fn change(rows: Mixtures<'_>) -> mokume_core::Result<f64> {
        Ok(ratio(&mixed(rows)?))
    }

    fn interference(share: f64) -> ScanMeasures {
        ScanMeasures {
            interference: Some(share),
            ..ScanMeasures::default()
        }
    }

    fn purity(share: f64) -> ScanMeasures {
        ScanMeasures {
            purity: Some(share),
            ..ScanMeasures::default()
        }
    }

    fn explained(share: f64) -> ScanMeasures {
        ScanMeasures {
            explained: Some(share),
            ..ScanMeasures::default()
        }
    }

    fn assert_close(actual: f64, expected: f64) {
        assert!((actual - expected).abs() < 1e-9, "{actual} vs {expected}");
    }

    /// The change that a row keeps when `share` of its signal is co-isolated.
    fn kept(share: f64) -> f64 {
        ((1.0 - share) * 0.4 + share * 0.25) / ((1.0 - share) * 0.1 + share * 0.25)
    }

    #[test]
    fn rows_with_co_isolated_signal_weigh_less() -> mokume_core::Result<()> {
        let shares = [0.0, 0.0, 0.6, 0.6, 0.6];
        assert_close(
            change(&shares.map(|share| (share, ScanMeasures::default())))?,
            kept(0.6),
        );
        assert_close(
            change(&shares.map(|share| (share, interference(share))))?,
            4.0,
        );
        assert_close(
            change(&shares.map(|share| (share, purity(1.0 - share))))?,
            4.0,
        );
        assert_close(
            change(&shares.map(|share| (share, explained(0.3 - 0.4 * share))))?,
            4.0,
        );
        Ok(())
    }

    #[test]
    fn a_median_lies_at_half_the_weight() {
        type Pairs<'a> = &'a [(f64, f64)];
        let cases: [(Pairs<'_>, Option<f64>); 11] = [
            (&[], None),
            (&[(7.0, 0.3)], Some(7.0)),
            (&[(1.0, 1.0), (0.0, 3.0)], Some(0.0)),
            (&[(1.0, 2.0), (0.0, 2.0)], Some(0.5)),
            (&[(5.0, 0.2), (1.0, 0.2), (2.0, 0.2)], Some(2.0)),
            (&[(9.0, 2.0), (0.0, 2.0), (5.0, 2.0), (1.0, 2.0)], Some(3.0)),
            (&[(0.0, 1.0), (1.0, 10.0), (2.0, 1.0)], Some(1.0)),
            // Weights that hold fewer than two values give the weighted median.
            (&[(0.0, 10.0), (1.0, 1.0), (2.0, 1.0)], Some(0.0)),
            (&[(0.0, 1.0), (1.0, 1.0), (2.0, 10.0)], Some(2.0)),
            // The weighted type 7 example of Akinshin (arXiv:2304.07265).
            (
                &[(1.0, 0.3), (2.0, 0.1), (3.0, 0.0), (4.0, 0.1), (5.0, 0.4)],
                Some(11.0 / 3.0),
            ),
            // 81/29 effective values: the weighted median 1 moves 23/29 of the way
            // to the type 7 median, which takes 28/29 from 1 and 1/29 from 5.
            (
                &[(0.0, 1.0), (1.0, 2.0), (5.0, 1.5)],
                Some(1.0 + 23.0 / 29.0 * (33.0 / 29.0 - 1.0)),
            ),
        ];
        for (pairs, expected) in cases {
            let actual = interpolated_median(&mut pairs.to_vec());
            match (actual, expected) {
                (Some(actual), Some(expected)) => assert_close(actual, expected),
                _ => assert_eq!(actual, expected, "{pairs:?}"),
            }
        }
    }

    #[test]
    fn a_value_of_little_weight_barely_moves_the_median() {
        type Pairs<'a> = &'a [(f64, f64)];
        let groups: [Pairs<'_>; 2] = [
            &[(0.0, 1.0), (1.0, 0.99)],
            &[(0.0, 1.0), (1.0, 1.1), (2.0, 0.9), (3.0, 1.0)],
        ];
        // The least weight a row gets, (1 - 0.95)^2.
        let light = 0.0025;
        for pairs in groups {
            let without = interpolated_median(&mut pairs.to_vec()).unwrap_or(f64::NAN);
            for value in [-1.0, 0.0, 0.5, 1.0, 1.5, 4.0] {
                let mut with = pairs.to_vec();
                with.push((value, light));
                let moved = interpolated_median(&mut with).unwrap_or(f64::NAN) - without;
                assert!(moved.abs() < 0.01, "{pairs:?} with {value}: {moved}");
            }
        }
    }

    #[test]
    fn a_median_does_not_depend_on_the_order_of_its_values() {
        let pairs = [(0.0, 1.0), (1.0, 0.4), (1.0, 0.9), (3.0, 0.2)];
        let mut reversed = pairs;
        reversed.reverse();
        assert_eq!(
            interpolated_median(&mut pairs.to_vec()),
            interpolated_median(&mut reversed)
        );
    }

    #[test]
    fn the_cleaner_of_two_rows_gives_the_value() -> mokume_core::Result<()> {
        let shares = [0.0, 0.6];
        let equal = change(&shares.map(|share| (share, ScanMeasures::default())))?;
        assert_close(equal.log2(), f64::midpoint(2.0, kept(0.6).log2()));
        let weighted = change(&shares.map(|share| (share, interference(share))))?;
        assert_close(weighted, 4.0);
        Ok(())
    }

    #[test]
    fn two_light_rows_do_not_pull_a_heavy_one() -> mokume_core::Result<()> {
        let shares = [0.0, 0.6, 0.6];
        // The interference is the added share itself: weights 1, 0.16 and 0.16,
        // which hold 1.66 rows, so the clean row gives the value.
        assert_close(
            change(&shares.map(|share| (share, interference(share))))?,
            4.0,
        );
        Ok(())
    }

    /// Log2 values of a protein from rows of a weight, their first sample and the
    /// log2 intensities from there on.
    fn profile(rows: &[(f64, u32, &[f64])]) -> Vec<f64> {
        let mut protein = ProteinRows::default();
        for &(_, first, values) in rows {
            let mean = values.iter().sum::<f64>() / values.len() as f64;
            let samples = (first..).map(SampleId);
            let centred = samples.zip(values.iter().map(|value| value - mean));
            protein.push(RunId(first), ScanMeasures::default(), mean, centred);
        }
        let proteins = [(ProteinId(0), protein)];
        let weighted = proteins[0].1.iter().zip(rows);
        let weighted = weighted.map(|(row, &(weight, ..))| WeightedRow::new(row, weight));
        let mut weighted = weighted.collect::<Vec<_>>();
        let values = protein_profile(&mut weighted, &Plexes::new(&proteins)).expect("a profile");
        let samples = rows
            .iter()
            .flat_map(|&(_, first, values)| (first..).take(values.len()))
            .collect::<std::collections::BTreeSet<_>>();
        assert_eq!(values.len(), samples.len());
        values.into_values().collect()
    }

    #[test]
    fn two_rows_share_the_shape_and_the_heavier_gives_the_size() {
        let values = profile(&[
            (3.0, 0, &[11.0, 11.0, 9.0, 9.0]),
            (1.0, 0, &[11.0, 9.0, 11.0, 9.0]),
        ]);
        // The shape is 1, 0.5, -0.5, -1 around 10, on which the heavier row has a
        // slope of 3 / 2.5.
        for (value, expected) in values.into_iter().zip([11.2, 10.6, 9.4, 8.8]) {
            assert_close(value, expected);
        }
    }

    #[test]
    fn a_row_of_little_weight_barely_changes_the_shape() {
        let clean: &[f64] = &[12.0, 10.0, 10.0, 12.0];
        let two = [(1.0, 0, clean), (0.9, 0, &[12.0, 12.0, 10.0, 10.0])];
        let with = [two[0], two[1], (0.0025, 0, clean)];
        for (value, without) in profile(&with).into_iter().zip(profile(&two)) {
            assert!((value - without).abs() < 0.01, "{value} vs {without}");
        }
    }

    #[test]
    fn a_sample_of_two_plexes_takes_the_median_of_all_its_rows() {
        let values = profile(&[
            (0.5, 0, &[10.0, 10.0, 10.0, 10.0, 10.0]),
            (0.5, 0, &[10.0, 10.0, 10.0, 10.0, 11.0]),
            (0.5, 0, &[10.0, 10.0, 10.0, 10.0, 12.0]),
            (0.5, 2, &[10.0, 10.0, 14.0, 10.0, 10.0, 10.0]),
            (0.5, 2, &[10.0, 10.0, 14.0, 10.0, 10.0, 10.0]),
        ]);
        // The fifth sample is highest in the rows of the second plex, so its median
        // is the 12 of the first one, 1.6 above the mean of that row; the first
        // sample has the middle of 0, -0.2 and -0.4.
        assert_close(values[4] - values[0], 1.8);
    }

    #[test]
    fn the_plexes_of_a_protein_share_one_size() {
        let values = profile(&[
            (1.0, 0, &[12.0, 10.0, 10.0, 10.0]),
            (0.5, 0, &[11.0, 10.0, 10.0, 10.0]),
            (1.0, 4, &[14.0, 10.0, 10.0, 10.0]),
            (0.5, 4, &[14.0, 10.0, 10.0, 10.0]),
        ]);
        // The second plex shows more of the profile and its rows agree, so the size
        // is 1 and the first plex keeps its shape, (2 * 2 + 1) / 3.
        assert_close(values[0] - values[1], 5.0 / 3.0);
        assert_close(values[4] - values[5], 4.0);
    }

    #[test]
    fn a_run_that_misses_samples_belongs_to_the_plex_that_has_them() {
        let values = profile(&[
            (0.5, 0, &[14.0, 12.0, 10.0, 10.0, 10.0]),
            (1.0, 1, &[11.0, 10.0, 10.0]),
        ]);
        // The shape is 3.667, 1, -0.333, -0.333, -0.333, taken to its size about
        // one centre.
        assert_close(values[0] - values[1], 2.0 * (values[1] - values[2]));
        assert_close(values[3], values[4]);
    }

    /// Another protein shows all four channels in run 0, and none shows the last
    /// one in run 1.
    #[test]
    fn rows_that_miss_different_channels_of_a_plex_share_its_centre() {
        let sizes = |second: u32| {
            let mut proteins = [ProteinRows::default(), ProteinRows::default()];
            let mut add = |protein: usize, run, first, values: [f64; 3]| {
                let mean = values.iter().sum::<f64>() / 3.0;
                let centred = (first..)
                    .map(SampleId)
                    .zip(values.map(|value| value - mean));
                proteins[protein].push(RunId(run), ScanMeasures::default(), mean, centred);
            };
            add(0, 0, 1, [10.0, 12.0, 15.0]);
            add(0, second, 0, [9.0, 11.0, 12.0]);
            add(1, 0, 0, [10.0, 10.0, 10.0]);
            add(1, 0, 1, [10.0, 10.0, 10.0]);
            let proteins = proteins.map(|rows| (ProteinId(0), rows));
            let rows = proteins[0].1.iter().zip([1.0, 0.5]);
            let mut rows = rows
                .map(|(row, weight)| WeightedRow::new(row, weight))
                .collect::<Vec<_>>();
            protein_profile(&mut rows, &Plexes::new(&proteins)).expect("a profile")
        };
        let (one_run, two_runs) = (sizes(0), sizes(1));
        assert_eq!(one_run.len(), 4);
        assert!(two_runs.keys().eq(one_run.keys()));
        for (sample, expected) in &one_run {
            assert_close(two_runs[sample], *expected);
        }
    }

    #[test]
    fn a_row_of_two_channels_does_not_set_the_size_of_five() {
        let values = profile(&[
            (0.5, 0, &[8.0, 8.1, 11.0, 11.0, 11.0]),
            (1.0, 0, &[8.0, 9.1]),
        ]);
        // The slopes on the shape are 0.976 and 1.435; the row of five gives 2.95.
        let change = values[2] - f64::midpoint(values[0], values[1]);
        assert!((change - 2.95 * 0.976).abs() < 0.01, "{change}");
    }

    #[test]
    fn rows_of_equal_weight_keep_the_size_of_their_shape() {
        let values = profile(&[
            (0.5, 0, &[11.0, 8.0, 9.0, 12.0]),
            (0.5, 0, &[11.0, 9.0, 9.0, 11.0]),
            (0.5, 0, &[12.0, 9.0, 8.0, 11.0]),
        ]);
        for (value, expected) in values.into_iter().zip([11.0, 9.0, 9.0, 11.0]) {
            assert_close(value, expected);
        }
    }

    #[test]
    fn the_heavier_row_decides_a_channel_that_two_of_three_rows_observe() {
        let values = profile(&[
            (1.0, 0, &[12.0, 10.0, 10.0, 10.0]),
            (0.4, 0, &[11.0, 10.0, 10.0, 10.0]),
            (0.4, 1, &[10.0, 10.0, 10.0, 10.0]),
        ]);
        assert_close(values[0] - values[1], 2.0);
    }

    #[test]
    fn plexes_without_a_common_sample_keep_the_levels_of_their_rows() {
        let values = profile(&[
            (0.3, 0, &[10.0, 9.5, 10.5, 10.0]),
            (0.7, 0, &[10.0, 11.0, 10.3, 10.2]),
            (1.0, 0, &[10.0, 9.9, 9.5, 10.3]),
            (1.0, 4, &[10.0; 4]),
            (1.0, 4, &[10.0; 4]),
        ]);
        let levels = values
            .chunks(4)
            .map(|plex| plex.iter().sum::<f64>() / 4.0)
            .collect::<Vec<_>>();
        let difference = levels[1] - levels[0];
        // The rows of the first plex lie at 9.925 to 10.375, the others at 10.
        assert!((-0.375..=0.075).contains(&difference), "{difference}");
    }

    #[test]
    fn rows_share_the_level_of_a_protein_by_their_weights() {
        let values = profile(&[
            (1.0, 0, &[9.0, 10.0, 10.0, 11.0]),
            (0.5, 0, &[11.0, 12.0, 12.0, 13.0]),
            (0.5, 0, &[12.0, 13.0, 13.0, 14.0]),
            (0.5, 0, &[15.0, 16.0, 16.0, 17.0]),
        ]);
        // The weights hold 25/7 rows; the middle 7/25 of the weight takes 1/7 from
        // the rows at 10 and 13 and 5/7 from the one at 12.
        let level = 83.0 / 7.0;
        for (value, offset) in values.into_iter().zip([-1.0, 0.0, 0.0, 1.0]) {
            assert_close(value, level + offset);
        }
    }

    #[test]
    fn rows_that_miss_different_channels_show_one_profile() -> mokume_core::Result<()> {
        let values = aggregate(&[
            (1, 0, &[100.0, 100.0, 800.0, 800.0, 200.0]),
            (2, 0, &[10.0, 10.0, 0.0, 80.0, 0.0]),
            (3, 0, &[0.0, 0.0, 8000.0, 8000.0, 2000.0]),
            (4, 0, &[0.0, 40.0, 320.0, 320.0, 0.0]),
        ])?;
        let value = |sample| cell(&values, 0, sample).unwrap_or(f64::NAN);
        for (sample, change) in [(1, 1.0), (2, 8.0), (3, 8.0), (4, 2.0)] {
            assert_close(value(sample) / value(0), change);
        }
        Ok(())
    }

    #[test]
    fn only_the_order_of_the_explained_current_counts() -> mokume_core::Result<()> {
        let shares = [0.0, 0.1, 0.25, 0.4, 0.6, 0.7];
        let linear = mixed(&shares.map(|share| (share, explained(1.0 - share))))?;
        let cubic = mixed(&shares.map(|share| (share, explained((1.0 - share).powi(3)))))?;
        assert_eq!(linear, cubic);
        assert_ne!(
            linear,
            mixed(&shares.map(|share| (share, ScanMeasures::default())))?
        );
        Ok(())
    }

    #[test]
    fn a_measure_that_does_not_follow_the_mixing_weighs_nothing() -> mokume_core::Result<()> {
        let rows = [
            (0.0, interference(0.6)),
            (0.0, interference(0.6)),
            (0.6, interference(0.0)),
            (0.6, interference(0.0)),
            (0.6, interference(0.0)),
        ];
        assert_close(change(&rows)?, kept(0.6));
        Ok(())
    }

    #[test]
    fn a_row_without_interference_takes_the_median_of_the_study() -> mokume_core::Result<()> {
        let rows = [
            (0.0, interference(0.0)),
            (0.0, interference(0.0)),
            (0.6, interference(0.6)),
            (0.6, interference(0.6)),
            (0.6, interference(0.6)),
            (0.3, ScanMeasures::default()),
        ];
        // Weights near 1 and 1, 0.16 for the others. If the last row weighed 1,
        // half the weight would lie between it and the clean rows.
        assert_close(change(&rows)?, 4.0);
        Ok(())
    }

    #[test]
    fn the_explained_current_is_compared_within_a_run() -> mokume_core::Result<()> {
        let shares = [0.0, 0.6, 0.6];
        let strong = shares.map(|share| (share, explained(1.0 - share)));
        let weak = shares.map(|share| (share, explained(0.1 * (1.0 - share))));
        assert_close(ratio(&study(&[&strong, &weak])?), 4.0);
        Ok(())
    }

    #[test]
    fn a_measure_with_one_value_changes_nothing() -> mokume_core::Result<()> {
        let shares = [0.0, 0.05, 0.1, 0.3, 0.45, 0.6, 0.7];
        let without = mixed(&shares.map(|share| (share, purity(1.0 - share))))?;
        for interference in [0.1, 0.2, 0.3, 0.6, 0.7] {
            let with = mixed(&shares.map(|share| {
                let measures = ScanMeasures {
                    interference: Some(interference),
                    ..purity(1.0 - share)
                };
                (share, measures)
            }))?;
            assert_eq!(with.len(), without.len());
            for (cell, value) in &with {
                let change = value / without[cell] - 1.0;
                // The fit of the weights settles within this.
                assert!(change.abs() < 1e-4, "{interference}: {change}");
            }
        }
        Ok(())
    }

    #[test]
    fn weighted_values_are_the_same_in_every_run() -> mokume_core::Result<()> {
        let rows = [0.0, 0.1, 0.25, 0.4, 0.6, 0.7].map(|share| {
            (
                share,
                ScanMeasures {
                    interference: Some(0.8 * share),
                    purity: Some(1.0 - share * share),
                    explained: Some(0.4 - 0.3 * share),
                },
            )
        });
        let first = mixed(&rows)?;
        for _ in 0..5 {
            assert_eq!(mixed(&rows)?, first);
        }
        Ok(())
    }
}
