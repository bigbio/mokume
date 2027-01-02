use super::*;

mod cases {
    use super::*;

    const LOADING: [f64; 4] = [0.0, 0.5, -0.3, 1.0];

    /// The log2 values of `proteins`, measured with the sample loadings and
    /// centred.
    fn centred(
        proteins: &[(&str, [Option<f64>; 4])],
        log2: bool,
    ) -> Result<Vec<Vec<f64>>, Box<dyn std::error::Error>> {
        let measured = proteins
            .iter()
            .map(|(name, values)| {
                let mut values = *values;
                for (value, loading) in values.iter_mut().zip(LOADING) {
                    *value = value.map(|value| {
                        let value = value + loading;
                        if log2 { value } else { value.exp2() }
                    });
                }
                (*name, values)
            })
            .collect::<Vec<_>>();
        let (mut matrix, samples, _) = batch_test_matrix(&measured);
        matrix.values_are_log2 = log2;
        matrix.apply_median_centering(false, log2);
        Ok(matrix.log2_rows(&samples)?.1)
    }

    fn assert_level(row: &[f64]) {
        let values = row
            .iter()
            .copied()
            .filter(|value| value.is_finite())
            .collect::<Vec<_>>();
        assert!(!values.is_empty(), "{row:?}");
        assert!(
            values.iter().all(|value| (value - values[0]).abs() < 1e-5),
            "{row:?}"
        );
    }

    #[test]
    fn a_change_across_the_median_level_does_not_shift_the_other_proteins()
    -> Result<(), Box<dyn std::error::Error>> {
        let same = |value| [Some(value); 4];
        let proteins = [
            ("P1", same(10.0)),
            ("P2", [Some(12.0), Some(12.0), Some(15.0), Some(15.0)]),
            ("P3", same(14.0)),
            ("P4", same(16.0)),
            ("P5", same(18.0)),
        ];
        for log2 in [false, true] {
            let rows = centred(&proteins, log2)?;
            for row in [0, 2, 3, 4] {
                assert_level(&rows[row]);
            }
            assert!((rows[1][2] - rows[1][0] - 3.0).abs() < 1e-5);
            assert!((rows[2][0] - rows[0][0] - 4.0).abs() < 1e-5);
        }
        Ok(())
    }

    #[test]
    fn proteins_that_some_samples_miss_do_not_shift_them() -> Result<(), Box<dyn std::error::Error>>
    {
        let first = |value| [Some(value), Some(value), None, None];
        let same = |value| [Some(value); 4];
        let rows = centred(
            &[
                ("P1", first(4.0)),
                ("P2", first(5.0)),
                ("P3", first(6.0)),
                ("P4", first(7.0)),
                ("P5", same(12.0)),
                ("P6", same(13.0)),
                ("P7", [None, None, None, Some(20.0)]),
            ],
            false,
        )?;
        rows.iter().for_each(|row| assert_level(row));
        Ok(())
    }

    #[test]
    fn a_sample_without_shared_proteins_keeps_its_values() -> Result<(), Box<dyn std::error::Error>>
    {
        let shared = |value| [Some(value), Some(value), Some(value), None];
        let rows = centred(
            &[
                ("P1", shared(10.0)),
                ("P2", shared(12.0)),
                ("P3", [None, None, None, Some(15.0)]),
            ],
            true,
        )?;
        assert_level(&rows[0]);
        assert_level(&rows[1]);
        assert_eq!(rows[2][3], 15.0 + LOADING[3]);
        Ok(())
    }

    #[test]
    fn a_blank_channel_does_not_move_the_levels() -> Result<(), Box<dyn std::error::Error>> {
        let blank = |value| [Some(value), Some(value), Some(value), Some(value - 9.0)];
        let rows = centred(
            &[
                ("P1", blank(10.0)),
                ("P2", blank(12.0)),
                ("P3", blank(15.0)),
            ],
            true,
        )?;
        rows.iter().for_each(|row| assert_level(row));
        assert!((9.7..=10.5).contains(&rows[0][0]), "{:?}", rows[0]);
        Ok(())
    }
}
