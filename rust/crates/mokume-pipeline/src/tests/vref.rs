use super::*;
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
                    sample,
                    peptide: PeptideId(0),
                    canonical: PeptideId(0),
                    species: PeptideId(0),
                    intensity,
                    ion_name: "",
                    sample_name: "",
                    data_file: "",
                    label: None,
                    charge: 2,
                    transferred: false,
                    replicate: None,
                    row,
                });
            }
        }
        aggregation.finalize(&allowed)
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
    fn missing_channel_is_centred_on_observed_channels() -> mokume_core::Result<()> {
        let values = aggregate(&[
            (1, 0, &[64.0, 64.0, 128.0, 128.0]),
            (2, 0, &[32.0, 0.0, 64.0, 64.0]),
        ])?;
        // Row means (log2): 6.5 and 17/3; the second row has no channel 1.
        let second_mean = 17.0 / 3.0;
        let scale = f64::midpoint(6.5, second_mean);
        let expected = [
            f64::midpoint(-0.5, 5.0 - second_mean),
            -0.5,
            f64::midpoint(0.5, 6.0 - second_mean),
            f64::midpoint(0.5, 6.0 - second_mean),
        ];
        for (sample, ratio) in expected.into_iter().enumerate() {
            let sample = u32::try_from(sample).unwrap_or(u32::MAX);
            let actual = cell(&values, 0, sample).unwrap_or(f64::NAN);
            let expected = (ratio + scale).exp2();
            assert!(
                (actual - expected).abs() < 1e-9,
                "{sample}: {actual} vs {expected}"
            );
        }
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
            charge: 2,
            transferred: false,
            replicate: None,
            row,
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
        let values = aggregation.finalize(&allowed)?;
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
            aggregation.push(AggregationMeasurement {
                protein: ProteinId(0),
                sample: SampleId(sample),
                peptide: PeptideId(0),
                canonical: PeptideId(0),
                species: PeptideId(0),
                intensity,
                ion_name: "",
                sample_name: "",
                data_file: "",
                label: None,
                charge: 2,
                transferred: false,
                replicate: None,
                row: 1,
            });
        }
        let allowed = HashSet::from([CellKey {
            protein: ProteinId(0),
            sample: SampleId(1),
        }]);
        let values = aggregation.finalize(&allowed)?;
        assert_eq!(values.len(), 1);
        assert!(cell(&values, 0, 1).is_some_and(|value| (value - 200.0).abs() < 1e-9));
        Ok(())
    }
}
