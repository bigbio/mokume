use super::*;
use crate::BTreeSet;
use crate::IrsMissingReference;
use crate::aggregation::{
    AggregationMeasurement, RatioAggregation, RatioFractionMerge, RatioNormalization,
};
use crate::plex::RunPlexes;
use crate::technical_replicates::TechnicalReplicate;

mod cases {
    use super::*;

    const REF_AND_CASE: [&str; 3] = ["ref", "case", "case2"];

    /// A ratio aggregation over the samples `ref` (the reference), `case` and
    /// `case2` of one plex, in data file `run.raw`.
    fn ratio_in_one_plex(
        normalization: RatioNormalization,
        min_unique_peptides: usize,
    ) -> RatioAggregation {
        RatioAggregation {
            records: Vec::new(),
            replicate_maxima: Default::default(),
            sample_names: HashMap::new(),
            reference_samples: HashSet::from([("ref".to_owned(), 0)]),
            reference_source: "the test".to_owned(),
            drop_plexes_without_reference: false,
            plexes: Arc::new(RunPlexes::new(
                REF_AND_CASE
                    .iter()
                    .map(|name| (("run".to_owned(), (*name).to_owned()), "p1".to_owned()))
                    .collect(),
            )),
            channel_plexes: HashMap::new(),
            measured: HashSet::new(),
            without_plex: BTreeSet::new(),
            fraction_merge: RatioFractionMerge::Mean,
            normalization,
            min_unique_peptides,
            peptide_ratios: HashMap::new(),
        }
    }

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

    /// Push one PSM of `peptide` of `protein`, measured in `sample`, in the
    /// data file named by the sample's run prefix (`r1.raw` for `r1_L`), or
    /// `run.raw` for a name without one.
    fn push_psm(
        ratio: &mut RatioAggregation,
        sample: (u32, &str),
        ids: (u32, u32),
        intensity: f64,
    ) {
        push_replicate_psm(ratio, sample, ids, None, intensity);
    }

    /// Push one PSM measured in a technical replicate of `sample`, in the
    /// data file named by the sample's run prefix as for [`push_psm`].
    fn push_replicate_psm(
        ratio: &mut RatioAggregation,
        sample: (u32, &str),
        ids: (u32, u32),
        replicate: Option<TechnicalReplicate>,
        intensity: f64,
    ) {
        let (sample, sample_name) = sample;
        let (data_file, label) = match sample_name.split_once("_") {
            Some((run, "L")) => (format!("{run}.raw"), "SILAC light"),
            Some((run, "H")) => (format!("{run}.raw"), "SILAC heavy"),
            _ => ("run.raw".to_owned(), sample_name),
        };
        let channel = (sample, sample_name, data_file.as_str(), label);
        ratio.push(AggregationMeasurement {
            replicate,
            ..channel_measurement(channel, ids, intensity)
        });
    }

    /// Push one PSM of `peptide` of `protein`, measured in `sample` in
    /// `data_file` at `label`.
    fn push_channel(
        ratio: &mut RatioAggregation,
        channel: (u32, &str, &str, &str),
        ids: (u32, u32),
        intensity: f64,
    ) {
        ratio.push(channel_measurement(channel, ids, intensity));
    }

    /// One PSM of `peptide` of `protein` without a technical replicate.
    fn channel_measurement<'a>(
        channel: (u32, &'a str, &'a str, &'a str),
        ids: (u32, u32),
        intensity: f64,
    ) -> AggregationMeasurement<'a> {
        let (sample, sample_name, data_file, label) = channel;
        let (protein, peptide) = ids;
        AggregationMeasurement {
            protein: ProteinId(protein),
            sample: SampleId(sample),
            peptide: PeptideId(peptide),
            canonical: PeptideId(peptide),
            species: PeptideId(peptide),
            intensity,
            ion_name: "",
            sample_name,
            data_file,
            label: Some(label),
            transferred: false,
            replicate: None,
            // The channels of one PSM share its source row.
            row: u64::from(peptide),
            run: RunId(0),
            measures: ScanMeasures::default(),
        }
    }

    #[test]
    fn ratio_max_averages_the_maxima_of_technical_replicates()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut ratio = ratio_in_one_plex(RatioNormalization::None, 1);
        ratio.fraction_merge = RatioFractionMerge::Max;
        push_psm(&mut ratio, (0, "ref"), (0, 0), 100.0);
        // Replicate 1 keeps 300 of its two fractions and replicate 2 has 500;
        // replicate 3 has no positive intensity and is not averaged.
        for (index, intensity) in [(0, 100.0), (0, 300.0), (1, 500.0), (2, 0.0)] {
            let replicate = Some(TechnicalReplicate { index, count: 3 });
            push_replicate_psm(&mut ratio, (1, "case"), (0, 0), replicate, intensity);
        }
        let case = CellKey {
            protein: ProteinId(0),
            sample: SampleId(1),
        };
        // log2(mean(300, 500) / 100)
        assert_eq!(ratio.finalize()?.get(&case).copied(), Some(2.0));
        Ok(())
    }

    #[test]
    fn peptides_without_a_ratio_are_not_counted() -> Result<(), Box<dyn std::error::Error>> {
        let names = REF_AND_CASE;
        let mut ratio = ratio_in_one_plex(RatioNormalization::None, 2);
        // Peptide 0 has a case ratio; peptide 1 has no reference intensity.
        for (sample, peptide, intensity) in [(0, 0, 100.0), (1, 0, 200.0), (1, 1, 300.0)] {
            push_psm(
                &mut ratio,
                (sample, names[sample as usize]),
                (0, peptide),
                intensity,
            );
        }
        let case = CellKey {
            protein: ProteinId(0),
            sample: SampleId(1),
        };
        assert_eq!(ratio.peptide_counts(), HashMap::from([(case, 1)]));
        // One peptide with a ratio is below `min_unique_peptides`.
        assert!(ratio.finalize()?.is_empty());
        Ok(())
    }

    #[test]
    fn a_peptide_counts_once_whatever_its_precursors() -> Result<(), Box<dyn std::error::Error>> {
        let mut ratio = ratio_in_one_plex(RatioNormalization::None, 2);
        // Precursors 0 and 1 of peptide 0 have log2 ratios 1 and 3, precursor
        // 2 of peptide 1 has 8.
        for (precursor, peptide, case) in [(0, 0, 2.0), (1, 0, 8.0), (2, 1, 256.0)] {
            for (sample, intensity) in [(0, 1.0), (1, case)] {
                let name = REF_AND_CASE[sample as usize];
                let channel = (sample, name, "run.raw", name);
                ratio.push(AggregationMeasurement {
                    canonical: PeptideId(peptide),
                    ..channel_measurement(channel, (0, precursor), intensity)
                });
            }
        }
        let case = CellKey {
            protein: ProteinId(0),
            sample: SampleId(1),
        };
        assert_eq!(ratio.peptide_counts(), HashMap::from([(case, 2)]));
        // The median of the peptide ratios 2 and 8, not of 1, 3 and 8.
        assert_eq!(ratio.finalize()?, HashMap::from([(case, 5.0)]));
        Ok(())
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
        let light = HashSet::from([("r1_L".to_owned(), 0), ("r2_L".to_owned(), 1)]);
        for value in [" silac LIGHT ", "nt=silac light;ac=pride:0000326"] {
            config.irs.sdrf_values = Some(vec![value.to_owned()]);
            let ratio = RatioAggregation::from_config(&config, Some(&typed), Some(&raw))?;
            assert_eq!(ratio.reference_samples, light, "{value}");
        }
        for value in ["SILAC lite", " "] {
            config.irs.sdrf_values = Some(vec![value.to_owned()]);
            let message = match RatioAggregation::from_config(&config, Some(&typed), Some(&raw)) {
                Ok(_) => return Err(format!("`{value}` matches no row and must fail").into()),
                Err(error) => error.to_string(),
            };
            assert!(
                message.contains(&format!("`{}` matched no row", value.trim()))
                    && message.contains("NT=SILAC heavy;AC=PRIDE:0000325"),
                "{message}"
            );
        }
        Ok(())
    }

    fn silac_ratio(
        reference_samples: &[&str],
    ) -> Result<RatioAggregation, Box<dyn std::error::Error>> {
        silac_ratio_with(SILAC_SDRF, None, reference_samples)
    }

    fn silac_ratio_with(
        sdrf: &str,
        plex_column: Option<&str>,
        reference_samples: &[&str],
    ) -> Result<RatioAggregation, Box<dyn std::error::Error>> {
        ratio_with_sdrf(sdrf, |config| {
            config.irs.plex_column = plex_column.map(ToOwned::to_owned);
            config.irs.reference_samples =
                Some(reference_samples.iter().map(|s| (*s).to_owned()).collect());
        })
    }

    fn ratio_with_sdrf(
        sdrf: &str,
        configure: impl FnOnce(&mut FeatureToProteinsConfig),
    ) -> Result<RatioAggregation, Box<dyn std::error::Error>> {
        let raw = SdrfRawTable::from_reader(sdrf.as_bytes())?;
        let typed = SdrfTable::from_reader(sdrf.as_bytes())?;
        let (_parquet_guard, parquet) = existing_dummy_path("ratio_silac_references")?;
        let mut config = base_config(parquet);
        config.quantification = QuantMethod::Ratio;
        config.filtering.min_unique_peptides = 1;
        configure(&mut config);
        Ok(RatioAggregation::from_config(
            &config,
            Some(&typed),
            Some(&raw),
        )?)
    }

    #[test]
    fn ratio_rejects_a_reference_missing_from_the_sdrf() {
        let message = match silac_ratio(&["r1_l", "r2_L"]) {
            Ok(_) => panic!("an unknown reference sample must be rejected"),
            Err(error) => error.to_string(),
        };
        assert!(
            message.contains("`r1_l` is not a `source name`"),
            "{message}"
        );
    }

    #[test]
    fn ratio_rejects_a_measured_plex_without_reference() -> Result<(), Box<dyn std::error::Error>> {
        let mut ratio = silac_ratio(&["r1_L"])?;
        for (sample, name) in [(0, "r1_L"), (1, "r1_H"), (2, "r2_H")] {
            push_psm(&mut ratio, (sample, name), (0, 0), 100.0);
        }
        let message = match ratio.finalize() {
            Ok(_) => return Err("a measured plex without reference must be rejected".into()),
            Err(error) => error.to_string(),
        };
        assert!(
            message.contains("reference sample with data in every plex")
                && message.contains("(r2_H)")
                && message.contains("--irs-missing-reference drop"),
            "{message}"
        );
        assert!(!message.contains("r1_"), "{message}");
        Ok(())
    }

    /// A ratio over `SILAC_SDRF` with reference `r1_L` that drops plexes
    /// without a reference; run r2 has no reference.
    fn silac_ratio_dropping_plexes() -> Result<RatioAggregation, Box<dyn std::error::Error>> {
        let raw = SdrfRawTable::from_reader(SILAC_SDRF.as_bytes())?;
        let typed = SdrfTable::from_reader(SILAC_SDRF.as_bytes())?;
        let (_parquet_guard, parquet) = existing_dummy_path("ratio_drop_plex")?;
        let mut config = base_config(parquet);
        config.irs.reference_samples = Some(vec!["r1_L".to_owned()]);
        config.irs.missing_reference = IrsMissingReference::Drop;
        config.filtering.min_unique_peptides = 1;
        Ok(RatioAggregation::from_config(
            &config,
            Some(&typed),
            Some(&raw),
        )?)
    }

    #[test]
    fn ratio_drops_a_plex_without_reference_on_request() -> Result<(), Box<dyn std::error::Error>> {
        let mut ratio = silac_ratio_dropping_plexes()?;
        for (sample, name, intensity) in [(0, "r1_L", 100.0), (1, "r1_H", 400.0), (2, "r2_H", 9.0)]
        {
            push_psm(&mut ratio, (sample, name), (0, 0), intensity);
        }
        let r1_heavy = CellKey {
            protein: ProteinId(0),
            sample: SampleId(1),
        };
        assert_eq!(ratio.finalize()?, HashMap::from([(r1_heavy, 2.0)]));

        // Dropping run r2 would leave no sample with a ratio.
        let mut ratio = silac_ratio_dropping_plexes()?;
        push_psm(&mut ratio, (0, "r1_L"), (0, 0), 100.0);
        push_psm(&mut ratio, (2, "r2_H"), (0, 0), 9.0);
        let message = match ratio.finalize() {
            Ok(_) => return Err("a run without any ratio must be rejected".into()),
            Err(error) => error.to_string(),
        };
        assert!(
            message.contains("no sample to quantify") && message.contains("(r2_H)"),
            "{message}"
        );
        Ok(())
    }

    #[test]
    fn ratio_rejects_data_of_reference_samples_only() -> Result<(), Box<dyn std::error::Error>> {
        assert!(silac_ratio(&["r1_L", "r1_H"])?.finalize()?.is_empty());

        let mut ratio = silac_ratio(&["r1_L", "r1_H"])?;
        push_psm(&mut ratio, (0, "r1_L"), (0, 0), 100.0);
        push_psm(&mut ratio, (1, "r1_H"), (0, 0), 400.0);
        let message = match ratio.finalize() {
            Ok(_) => return Err("data of reference samples only must be rejected".into()),
            Err(error) => error.to_string(),
        };
        assert!(
            message
                .contains("reference sample (`r1_H`, `r1_L`), selected by --irs-reference-sample"),
            "{message}"
        );
        Ok(())
    }

    #[test]
    fn ratio_names_the_default_pattern_that_selected_every_sample()
    -> Result<(), Box<dyn std::error::Error>> {
        // `ref` of the default pattern matches `prefrontal`.
        let sdrf = concat!(
            "source name\tcomment[data file]\tcomment[label]\tcharacteristics[organism part]\n",
            "r1_L\tr1.raw\tSILAC light\tprefrontal cortex\n",
            "r1_H\tr1.raw\tSILAC heavy\tprefrontal cortex\n",
        );
        let raw = SdrfRawTable::from_reader(sdrf.as_bytes())?;
        let typed = SdrfTable::from_reader(sdrf.as_bytes())?;
        let (_parquet_guard, parquet) = existing_dummy_path("ratio_default_pattern")?;
        let config = base_config(parquet);
        let mut ratio = RatioAggregation::from_config(&config, Some(&typed), Some(&raw))?;
        push_psm(&mut ratio, (0, "r1_L"), (0, 0), 100.0);
        push_psm(&mut ratio, (1, "r1_H"), (0, 0), 400.0);
        let message = match ratio.finalize() {
            Ok(_) => return Err("data of reference samples only must be rejected".into()),
            Err(error) => error.to_string(),
        };
        assert!(
            message.contains("selected by the default pattern `pool|powder|ref|reference|bridge`"),
            "{message}"
        );
        Ok(())
    }

    #[test]
    fn ratio_rejects_a_plex_whose_reference_has_no_data() -> Result<(), Box<dyn std::error::Error>>
    {
        let mut ratio = silac_ratio(&["r1_L", "r2_L"])?;
        for (sample, name) in [(0, "r1_L"), (1, "r1_H"), (2, "r2_H")] {
            push_psm(&mut ratio, (sample, name), (0, 0), 100.0);
        }
        let message = match ratio.finalize() {
            Ok(_) => return Err("a plex whose reference has no data must be rejected".into()),
            Err(error) => error.to_string(),
        };
        assert!(message.contains("(r2_H)"), "{message}");
        Ok(())
    }

    #[test]
    fn ratio_rejects_a_measured_sample_without_plex() -> Result<(), Box<dyn std::error::Error>> {
        // The plex cell of r2_H is empty, and r2_L (in the SDRF, no data) has none either.
        let sdrf = concat!(
            "source name\tcomment[data file]\tcomment[label]\tfactor value[plex]\n",
            "r1_L\tr1.raw\tSILAC light\tA\n",
            "r1_H\tr1.raw\tSILAC heavy\tA\n",
            "r2_L\tr2.raw\tSILAC light\t\n",
            "r2_H\tr2.raw\tSILAC heavy\t\n",
        );
        let plex_column = Some("factor value[plex]");
        let mut ratio = silac_ratio_with(sdrf, plex_column, &["r1_L", "r2_L"])?;
        push_psm(&mut ratio, (0, "r1_L"), (0, 0), 100.0);
        push_psm(&mut ratio, (1, "r1_H"), (0, 0), 400.0);
        assert!(ratio.finalize().is_ok());

        let mut ratio = silac_ratio_with(sdrf, plex_column, &["r1_L", "r2_L"])?;
        for (sample, name) in [(0, "r1_L"), (1, "r1_H"), (2, "r2_H")] {
            push_psm(&mut ratio, (sample, name), (0, 0), 100.0);
        }
        let message = match ratio.finalize() {
            Ok(_) => return Err("a measured sample without plex must be rejected".into()),
            Err(error) => error.to_string(),
        };
        assert!(message.contains("`r2_H` has data but no plex"), "{message}");
        Ok(())
    }

    #[test]
    fn ratio_ignores_sdrf_plexes_without_data() -> Result<(), Box<dyn std::error::Error>> {
        // Run r2 is in the SDRF but not in the data, and has no reference.
        let mut ratio = silac_ratio(&["r1_L"])?;
        push_psm(&mut ratio, (0, "r1_L"), (0, 0), 100.0);
        push_psm(&mut ratio, (1, "r1_H"), (0, 0), 400.0);
        let proteins = ratio.finalize()?;
        let key = CellKey {
            protein: ProteinId(0),
            sample: SampleId(1),
        };
        assert_eq!(proteins.get(&key).copied(), Some(2.0));
        Ok(())
    }

    #[test]
    fn median_normalization_centres_each_sample() -> Result<(), Box<dyn std::error::Error>> {
        let mut ratio = ratio_in_one_plex(RatioNormalization::Median, 1);
        // Mixing errors of 2x (`case`) and 4x (`case2`): proteins 0-2 are
        // unchanged and protein 3 is 4x, so only per-sample centring gives 0 and 2.
        let mut peptide = 0;
        for protein in 0..4_u32 {
            let fold = if protein == 3 { 4.0 } else { 1.0 };
            for _ in 0..2 {
                push_psm(&mut ratio, (0, "ref"), (protein, peptide), 100.0);
                push_psm(&mut ratio, (1, "case"), (protein, peptide), 200.0 * fold);
                push_psm(&mut ratio, (2, "case2"), (protein, peptide), 400.0 * fold);
                peptide += 1;
            }
        }
        let proteins = ratio.finalize()?;
        for (protein, sample) in (0..4_u32).flat_map(|p| [(p, 1), (p, 2)]) {
            let key = CellKey {
                protein: ProteinId(protein),
                sample: SampleId(sample),
            };
            let expected = if protein == 3 { 2.0 } else { 0.0 };
            let value = proteins.get(&key).copied().unwrap_or(f64::NAN);
            assert!(
                (value - expected).abs() < 1e-12,
                "protein {protein}, sample {sample}: {value}"
            );
        }
        Ok(())
    }
    /// A ratio over `sdrf` with reference `reference` and `--min-unique 1`.
    fn ratio_over(
        sdrf: &str,
        plex_column: Option<&str>,
        reference: &str,
    ) -> Result<RatioAggregation, Box<dyn std::error::Error>> {
        silac_ratio_with(sdrf, plex_column, &[reference])
    }

    fn protein_ratio(proteins: &HashMap<CellKey, f64>, sample: u32) -> f64 {
        let key = CellKey {
            protein: ProteinId(0),
            sample: SampleId(sample),
        };
        proteins.get(&key).copied().unwrap_or(f64::NAN)
    }

    #[test]
    fn label_swap_with_reused_names_gives_one_ratio_per_run()
    -> Result<(), Box<dyn std::error::Error>> {
        let sdrf = concat!(
            "source name\tcomment[data file]\tcomment[label]\n",
            "case\tfwd.raw\tSILAC heavy\n",
            "control\tfwd.raw\tSILAC light\n",
            "case\trev.raw\tSILAC light\n",
            "control\trev.raw\tSILAC heavy\n",
        );
        let mut ratio = ratio_over(sdrf, None, "control")?;
        for (file, case_label, control_label, case) in [
            ("fwd.raw", "SILAC heavy", "SILAC light", 200.0),
            ("rev.raw", "SILAC light", "SILAC heavy", 900.0),
        ] {
            push_channel(&mut ratio, (0, "case", file, case_label), (0, 0), case);
            push_channel(
                &mut ratio,
                (1, "control", file, control_label),
                (0, 0),
                100.0,
            );
        }
        // log2 2 and log2 9: each run counts once, not the averaged intensities.
        let expected = (2.0_f64.log2() + 9.0_f64.log2()) / 2.0;
        let value = protein_ratio(&ratio.finalize()?, 0);
        assert!((value - expected).abs() < 1e-12, "{value}");
        Ok(())
    }

    #[test]
    fn ratio_max_averages_technical_replicates_within_each_plex()
    -> Result<(), Box<dyn std::error::Error>> {
        let sdrf = concat!(
            "source name\tcomment[data file]\tcomment[label]\n",
            "case\tfwd.raw\tSILAC heavy\n",
            "control\tfwd.raw\tSILAC light\n",
            "case\trev.raw\tSILAC light\n",
            "control\trev.raw\tSILAC heavy\n",
        );
        let mut ratio = ratio_over(sdrf, None, "control")?;
        ratio.fraction_merge = RatioFractionMerge::Max;
        for (file, case_label, control_label, replicates) in [
            ("fwd.raw", "SILAC heavy", "SILAC light", [200.0, 600.0]),
            ("rev.raw", "SILAC light", "SILAC heavy", [800.0, 800.0]),
        ] {
            for (index, case) in (0..).zip(replicates) {
                let replicate = Some(TechnicalReplicate { index, count: 2 });
                let channel = (0, "case", file, case_label);
                let measurement = channel_measurement(channel, (0, 0), case);
                ratio.push(AggregationMeasurement {
                    replicate,
                    ..measurement
                });
            }
            let channel = (1, "control", file, control_label);
            push_channel(&mut ratio, channel, (0, 0), 100.0);
        }
        // log2 4 in fwd and log2 8 in rev: each plex averages its own replicates.
        assert_eq!(protein_ratio(&ratio.finalize()?, 0), 2.5);
        Ok(())
    }

    #[test]
    fn a_reference_name_shared_by_experiments_serves_each_run()
    -> Result<(), Box<dyn std::error::Error>> {
        let sdrf = concat!(
            "source name\tcomment[data file]\tcomment[label]\tcomment[plex]\n",
            "mix\te1.raw\tSILAC heavy\tE1\n",
            "case1\te1.raw\tSILAC light\tE1\n",
            "mix\te2.raw\tSILAC heavy\tE2\n",
            "case2\te2.raw\tSILAC light\tE2\n",
        );
        for plex_column in [None, Some("comment[plex]")] {
            // Only run e1 has data; the SDRF rows of e2 must not change its plex.
            let mut ratio = ratio_over(sdrf, plex_column, "mix")?;
            push_channel(
                &mut ratio,
                (0, "mix", "e1.raw", "SILAC heavy"),
                (0, 0),
                100.0,
            );
            push_channel(
                &mut ratio,
                (1, "case1", "e1.raw", "SILAC light"),
                (0, 0),
                400.0,
            );
            assert_eq!(protein_ratio(&ratio.finalize()?, 1), 2.0, "{plex_column:?}");

            let mut ratio = ratio_over(sdrf, plex_column, "mix")?;
            for (file, case, intensity) in [
                ("e1.raw", (1, "case1"), 400.0),
                ("e2.raw", (2, "case2"), 50.0),
            ] {
                push_channel(&mut ratio, (0, "mix", file, "SILAC heavy"), (0, 0), 100.0);
                push_channel(
                    &mut ratio,
                    (case.0, case.1, file, "SILAC light"),
                    (0, 0),
                    intensity,
                );
            }
            let proteins = ratio.finalize()?;
            assert_eq!(protein_ratio(&proteins, 1), 2.0, "{plex_column:?}");
            assert_eq!(protein_ratio(&proteins, 2), -1.0, "{plex_column:?}");
        }
        Ok(())
    }

    #[test]
    fn an_empty_plex_cell_does_not_take_the_plex_of_another_row()
    -> Result<(), Box<dyn std::error::Error>> {
        let sdrf = concat!(
            "source name\tcomment[data file]\tcomment[label]\tcomment[plex]\n",
            "ref\ta.raw\tSILAC light\tA\n",
            "test\ta.raw\tSILAC heavy\t\n",
            "ref\tb.raw\tSILAC light\tB\n",
            "test\tb.raw\tSILAC heavy\tB\n",
        );
        let mut ratio = ratio_over(sdrf, Some("comment[plex]"), "ref")?;
        push_channel(
            &mut ratio,
            (0, "ref", "b.raw", "SILAC light"),
            (0, 0),
            1600.0,
        );
        push_channel(
            &mut ratio,
            (0, "ref", "a.raw", "SILAC light"),
            (0, 0),
            100.0,
        );
        push_channel(
            &mut ratio,
            (1, "test", "a.raw", "SILAC heavy"),
            (0, 0),
            400.0,
        );
        let message = match ratio.finalize() {
            Ok(proteins) => return Err(format!("must fail, got {proteins:?}").into()),
            Err(error) => error.to_string(),
        };
        assert!(message.contains("`test` has data but no plex"), "{message}");
        Ok(())
    }

    #[test]
    fn median_normalization_centres_each_sample_within_each_plex()
    -> Result<(), Box<dyn std::error::Error>> {
        let sdrf = concat!(
            "source name\tcomment[data file]\tcomment[label]\tcomment[plex]\n",
            "ref\ta.raw\tSILAC light\tA\n",
            "case\ta.raw\tSILAC heavy\tA\n",
            "ref\tb.raw\tSILAC light\tB\n",
            "case\tb.raw\tSILAC heavy\tB\n",
        );
        let mut ratio = ratio_with_sdrf(sdrf, |config| {
            config.irs.plex_column = Some("comment[plex]".to_owned());
            config.irs.reference_samples = Some(vec!["ref".to_owned()]);
            config.ratio.normalization = "median".to_owned();
        })?;
        for (file, log_ratios) in [
            ("a.raw", &[2.0, 8.0][..]),
            ("b.raw", &[10.0, 16.0, 0.0][..]),
        ] {
            for (protein, &value) in (0_u32..).zip(log_ratios) {
                push_channel(
                    &mut ratio,
                    (0, "ref", file, "SILAC light"),
                    (protein, protein),
                    1.0,
                );
                push_channel(
                    &mut ratio,
                    (1, "case", file, "SILAC heavy"),
                    (protein, protein),
                    f64::exp2(value),
                );
            }
        }
        let expected = (0_u32..)
            .zip([-1.5, 4.5, -10.0])
            .map(|(protein, value)| {
                let key = CellKey {
                    protein: ProteinId(protein),
                    sample: SampleId(1),
                };
                (key, value)
            })
            .collect::<HashMap<_, _>>();
        assert_eq!(ratio.finalize()?, expected);
        Ok(())
    }

    #[test]
    fn explicit_plex_uses_the_data_file_parsed_from_uri() -> Result<(), Box<dyn std::error::Error>>
    {
        let sdrf = concat!(
            "source name\tcomment[data file]\tcomment[file uri]\tcomment[label]\tcomment[plex]\n",
            "ref\ta.raw\t\tSILAC light\tA\n",
            "case\t\tfile:///example/a.raw\tSILAC heavy\tA\n",
        );
        let typed = SdrfTable::from_reader(sdrf.as_bytes())?;
        let mut ratio = ratio_over(sdrf, Some("comment[plex]"), "ref")?;
        for (sample, label, intensity) in [(0, "SILAC light", 100.0), (1, "SILAC heavy", 400.0)] {
            let record = typed.lookup("a", Some(label))?;
            push_channel(
                &mut ratio,
                (sample, &record.sample_accession, &record.data_file, label),
                (0, 0),
                intensity,
            );
        }
        assert_eq!(protein_ratio(&ratio.finalize()?, 1), 2.0);
        Ok(())
    }

    #[test]
    fn missing_plex_is_reported_for_the_measured_label_even_if_the_sample_matches()
    -> Result<(), Box<dyn std::error::Error>> {
        let sdrf = concat!(
            "source name\tcomment[data file]\tcomment[label]\tcomment[plex]\n",
            "ref\ta.raw\tSILAC light\tA\n",
            "case\ta.raw\tSILAC heavy\tA\n",
            "case\ta.raw\tSILAC medium\t\n",
        );
        let mut ratio = ratio_over(sdrf, Some("comment[plex]"), "ref")?;
        push_channel(
            &mut ratio,
            (0, "ref", "a.raw", "SILAC light"),
            (0, 0),
            100.0,
        );
        push_channel(
            &mut ratio,
            (1, "case", "a.raw", "SILAC medium"),
            (0, 0),
            400.0,
        );
        let message = ratio
            .finalize()
            .expect_err("measured label has no plex")
            .to_string();
        assert!(
            message.contains("`case` has data but no plex")
                && message.contains("data file `a.raw`, label `SILAC medium`"),
            "{message}"
        );
        Ok(())
    }

    #[test]
    fn sdrf_reference_value_applies_only_in_the_matching_plex()
    -> Result<(), Box<dyn std::error::Error>> {
        let sdrf = concat!(
            "source name\tcomment[data file]\tcomment[label]\tcomment[plex]\tcomment[role]\n",
            "ref\ta.raw\tSILAC light\tA\tNT=reference;AC=EXAMPLE:1\n",
            "case_a\ta.raw\tSILAC heavy\tA\tsample\n",
            "ref\tb.raw\tSILAC light\tB\tNT=reference;AC=EXAMPLE:2\n",
            "case_b\tb.raw\tSILAC heavy\tB\tsample\n",
        );
        let mut ratio = ratio_with_sdrf(sdrf, |config| {
            config.irs.plex_column = Some("comment[plex]".to_owned());
            config.irs.sdrf_column = Some("comment[role]".to_owned());
            config.irs.sdrf_values = Some(vec!["NT=reference;AC=EXAMPLE:1".to_owned()]);
            config.irs.missing_reference = IrsMissingReference::Drop;
        })?;
        for (file, sample, name, reference, intensity) in [
            ("a.raw", 1, "case_a", 100.0, 400.0),
            ("b.raw", 2, "case_b", 200.0, 100.0),
        ] {
            push_channel(
                &mut ratio,
                (0, "ref", file, "SILAC light"),
                (0, 0),
                reference,
            );
            push_channel(
                &mut ratio,
                (sample, name, file, "SILAC heavy"),
                (0, 0),
                intensity,
            );
        }
        let proteins = ratio.finalize()?;
        assert_eq!(
            proteins,
            HashMap::from([(
                CellKey {
                    protein: ProteinId(0),
                    sample: SampleId(1)
                },
                2.0
            )])
        );
        Ok(())
    }

    #[test]
    fn a_full_ontology_value_matches_its_accession_too() -> Result<(), Box<dyn std::error::Error>> {
        let sdrf = concat!(
            "source name\tcomment[data file]\tcomment[label]\tcharacteristics[role]\n",
            "one\tr1.raw\tSILAC light\tNT=reference;AC=EXAMPLE:1\n",
            "two\tr1.raw\tSILAC heavy\tAC=EXAMPLE:2;NT=reference\n",
            "three\tr1.raw\tSILAC medium\tsample\n",
        );
        let raw = SdrfRawTable::from_reader(sdrf.as_bytes())?;
        let typed = SdrfTable::from_reader(sdrf.as_bytes())?;
        let (_parquet_guard, parquet) = existing_dummy_path("ratio_full_ontology_value")?;
        let mut config = base_config(parquet);
        config.irs.sdrf_column = Some("characteristics[role]".to_owned());
        for (value, expected) in [
            ("NT=reference;AC=EXAMPLE:1", &["one"][..]),
            ("ac=example:2; nt=REFERENCE", &["two"][..]),
            ("NT=reference", &["one", "two"][..]),
            ("reference", &["one", "two"][..]),
        ] {
            config.irs.sdrf_values = Some(vec![value.to_owned()]);
            let ratio = RatioAggregation::from_config(&config, Some(&typed), Some(&raw))?;
            let expected = expected
                .iter()
                .map(|s| ((*s).to_owned(), 0))
                .collect::<HashSet<_>>();
            assert_eq!(ratio.reference_samples, expected, "{value}");
        }
        Ok(())
    }
}
use std::sync::Arc;
