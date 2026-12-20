use super::*;

mod cases {
    use super::*;

    #[test]
    fn peptide_sums_follow_stable_id_order() {
        let expected = HashMap::from([
            (PeptideId::new(0), 1.0),
            (PeptideId::new(1), 1.0),
            (PeptideId::new(2), 1.0e16),
        ]);
        let reordered = HashMap::from([
            (PeptideId::new(2), 1.0e16),
            (PeptideId::new(0), 1.0),
            (PeptideId::new(1), 1.0),
        ]);

        assert_eq!(
            sum_peptide_values(&expected),
            sum_peptide_values(&reordered)
        );
        assert_eq!(sum_peptide_values(&expected), (1.0 + 1.0) + 1.0e16);
    }

    #[test]
    fn canonical_sums_follow_stable_id_order() {
        let canonical = PeptideId::new(9);
        let peptide_to_canonical = (0..3)
            .map(|id| (PeptideId::new(id), canonical))
            .collect::<HashMap<_, _>>();
        // Each map draws its own hash seed, so iteration orders differ.
        for _ in 0..32 {
            let peptides = HashMap::from([
                (PeptideId::new(2), 1.0e16),
                (PeptideId::new(0), 1.0),
                (PeptideId::new(1), 1.0),
            ]);
            let summed = sum_canonical_cell(&peptides, &peptide_to_canonical);
            assert_eq!(summed[&canonical], (1.0 + 1.0) + 1.0e16);
        }
    }

    /// Normalize one cell whose three peptidoforms share a canonical peptide.
    /// 1 + 2^-53 + 2^-53 is 1 when 1 comes first and 1 + 2^-52 otherwise, so
    /// a sum in HashMap order changes between fresh maps.
    fn normalize_order_sensitive_cell(method: SampleNormalizationMethod) -> Vec<(PeptideId, f64)> {
        let canonical = PeptideId::new(9);
        let peptide_to_canonical = (0..3)
            .map(|id| (PeptideId::new(id), canonical))
            .collect::<HashMap<_, _>>();
        let mut samples = StringIdRegistry::<SampleId>::new();
        let sample = samples.get_or_insert("S1").expect("sample id");
        let cell = CellKey {
            protein: ProteinId::new(0),
            sample,
        };
        let tiny = f64::EPSILON / 2.0;
        let mut cells = HashMap::from([(
            cell,
            HashMap::from([
                (PeptideId::new(0), 1.0),
                (PeptideId::new(1), tiny),
                (PeptideId::new(2), tiny),
            ]),
        )]);
        apply_dataset_norm_to_peptide_cells(
            &mut cells,
            method,
            &HashSet::from([cell]),
            &peptide_to_canonical,
            &samples,
        );
        let mut values = cells[&cell]
            .iter()
            .map(|(id, value)| (*id, *value))
            .collect::<Vec<_>>();
        values.sort_unstable_by_key(|(id, _)| *id);
        values
    }

    #[test]
    fn quantile_and_loess_sum_peptidoforms_in_stable_id_order() {
        for method in [
            SampleNormalizationMethod::Quantile,
            SampleNormalizationMethod::Loess,
        ] {
            let first = normalize_order_sensitive_cell(method);
            for _ in 0..32 {
                let again = normalize_order_sensitive_cell(method);
                assert_eq!(
                    again
                        .iter()
                        .map(|(id, value)| (*id, value.to_bits()))
                        .collect::<Vec<_>>(),
                    first
                        .iter()
                        .map(|(id, value)| (*id, value.to_bits()))
                        .collect::<Vec<_>>(),
                    "{method:?}"
                );
            }
        }
    }
}
