use super::*;
use crate::aggregation::{
    AggregationMeasurement, RatioAggregation, RatioFractionMerge, RatioNormalization,
};

mod cases {
    use super::*;

    #[test]
    fn reference_detection_uses_real_regex_and_explicit_priority()
    -> Result<(), Box<dyn std::error::Error>> {
        let text = concat!(
            "source name\tcomment[data file]\tfactor value[role]\tcharacteristics[pooled sample]\n",
            "S1\ta.raw\tordinary\tnot pooled\n",
            "S2\tb.raw\tBridge-42\tpooled\n",
            "S3\tc.raw\tbridge-X\tnot pooled\n",
        );
        let raw = SdrfRawTable::from_reader(text.as_bytes())?;
        let typed = SdrfTable::from_reader(text.as_bytes())?;
        assert_eq!(
            detect_reference_samples(&raw, r"^bridge-\d+$")?,
            vec!["S2".to_owned()]
        );
        assert!(detect_reference_samples(&raw, "[").is_err());

        let explicit = IrsConfig {
            reference_samples: Some(vec!["S1".to_owned()]),
            ..IrsConfig::default()
        };
        assert_eq!(
            resolve_irs_reference_samples(&typed, &raw, &explicit)?,
            vec!["S1".to_owned()]
        );

        let custom_regex = IrsConfig {
            reference_regex: "^ordinary$".to_owned(),
            ..IrsConfig::default()
        };
        assert_eq!(
            resolve_irs_reference_samples(&typed, &raw, &custom_regex)?,
            vec!["S1".to_owned()]
        );
        Ok(())
    }

    #[test]
    fn peptides_without_a_ratio_are_not_counted() {
        let names = ["ref", "case"];
        let mut ratio = RatioAggregation {
            records: Vec::new(),
            sample_names: HashMap::new(),
            reference_samples: HashSet::from(["ref".to_owned()]),
            sample_to_plex: names
                .iter()
                .map(|name| ((*name).to_owned(), "p1".to_owned()))
                .collect(),
            fraction_merge: RatioFractionMerge::Mean,
            normalization: RatioNormalization::None,
            min_unique_peptides: 2,
            peptide_ratios: HashMap::new(),
        };
        // Peptide 0 has a case ratio; peptide 1 has no reference intensity.
        for (sample, peptide, intensity) in [(0, 0, 100.0), (1, 0, 200.0), (1, 1, 300.0)] {
            ratio.push(AggregationMeasurement {
                protein: ProteinId(0),
                sample: SampleId(sample),
                peptide: PeptideId(peptide),
                canonical: PeptideId(peptide),
                species: PeptideId(peptide),
                intensity,
                ion_name: "",
                sample_name: names[sample as usize],
                charge: 2,
                transferred: false,
                // The reporter channels of one PSM share its source row.
                row: u64::from(peptide),
            });
        }
        let case = CellKey {
            protein: ProteinId(0),
            sample: SampleId(1),
        };
        assert_eq!(ratio.peptide_counts(), HashMap::from([(case, 1)]));
        // One peptide with a ratio is below `min_unique_peptides`.
        assert!(ratio.finalize().is_empty());
    }

    const SILAC_SDRF: &str = concat!(
        "source name\tcomment[data file]\tcomment[label]\n",
        "r1_L\tr1.raw\tNT=SILAC light;AC=PRIDE:0000326\n",
        "r1_H\tr1.raw\tNT=SILAC heavy;AC=PRIDE:0000325\n",
        "r2_L\tr2.raw\tAC=PRIDE:0000326;NT=SILAC light\n",
        "r2_H\tr2.raw\tAC=PRIDE:0000325;NT=SILAC heavy\n",
    );

    #[test]
    fn ratio_reference_matches_the_label_term_name() -> Result<(), Box<dyn std::error::Error>> {
        let raw = SdrfRawTable::from_reader(SILAC_SDRF.as_bytes())?;
        let typed = SdrfTable::from_reader(SILAC_SDRF.as_bytes())?;
        let (_parquet_guard, parquet) = existing_dummy_path("ratio_label_reference")?;
        let mut config = base_config(parquet);
        config.irs.sdrf_column = Some("Comment[label]".to_owned());
        config.irs.sdrf_values = Some(vec![" silac LIGHT ".to_owned()]);
        let ratio = RatioAggregation::from_config(&config, Some(&typed), Some(&raw))?;
        assert_eq!(
            ratio.reference_samples,
            HashSet::from(["r1_L".to_owned(), "r2_L".to_owned()])
        );
        Ok(())
    }

    #[test]
    fn ratio_rejects_a_plex_without_reference() -> Result<(), Box<dyn std::error::Error>> {
        let raw = SdrfRawTable::from_reader(SILAC_SDRF.as_bytes())?;
        let typed = SdrfTable::from_reader(SILAC_SDRF.as_bytes())?;
        let (_parquet_guard, parquet) = existing_dummy_path("ratio_plex_without_reference")?;
        let mut config = base_config(parquet);
        config.irs.reference_samples = Some(vec!["r1_L".to_owned()]);
        let message = match RatioAggregation::from_config(&config, Some(&typed), Some(&raw)) {
            Ok(_) => return Err("a plex without reference must be rejected".into()),
            Err(error) => error.to_string(),
        };
        assert!(
            message.contains("reference sample in every plex") && message.contains("r2_H, r2_L"),
            "{message}"
        );
        assert!(!message.contains("r1_"), "{message}");
        Ok(())
    }

    #[test]
    fn median_normalization_centres_each_sample() {
        let names = ["ref", "case"];
        let mut ratio = RatioAggregation {
            records: Vec::new(),
            sample_names: HashMap::new(),
            reference_samples: HashSet::from(["ref".to_owned()]),
            sample_to_plex: names
                .iter()
                .map(|name| ((*name).to_owned(), "p1".to_owned()))
                .collect(),
            fraction_merge: RatioFractionMerge::Mean,
            normalization: RatioNormalization::Median,
            min_unique_peptides: 1,
            peptide_ratios: HashMap::new(),
        };
        // A 2x mixing error on every peptide: proteins 0-2 are unchanged, protein 3 is 4x.
        let mut peptide = 0;
        for protein in 0..4_u32 {
            let fold = if protein == 3 { 8.0 } else { 2.0 };
            for _ in 0..2 {
                for (sample, intensity) in [(0, 100.0), (1, 100.0 * fold)] {
                    ratio.push(AggregationMeasurement {
                        protein: ProteinId(protein),
                        sample: SampleId(sample),
                        peptide: PeptideId(peptide),
                        canonical: PeptideId(peptide),
                        species: PeptideId(peptide),
                        intensity,
                        ion_name: "",
                        sample_name: names[sample as usize],
                        charge: 2,
                        transferred: false,
                        row: u64::from(peptide),
                    });
                }
                peptide += 1;
            }
        }
        let proteins = ratio.finalize();
        for protein in 0..4_u32 {
            let key = CellKey {
                protein: ProteinId(protein),
                sample: SampleId(1),
            };
            let expected = if protein == 3 { 2.0 } else { 0.0 };
            let value = proteins.get(&key).copied().unwrap_or(f64::NAN);
            assert!(
                (value - expected).abs() < 1e-12,
                "protein {protein}: {value}"
            );
        }
    }
}
