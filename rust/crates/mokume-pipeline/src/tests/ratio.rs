use super::*;
use crate::aggregation::{AggregationMeasurement, RatioAggregation, RatioFractionMerge};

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
}
