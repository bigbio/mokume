use super::*;

// Opt-in filter pipeline (`--filter-charge-states 2 --filter-max-missed-cleavages 0`,
// --skip_normalization, no --sdrf). The per-row filters run during ingest, before
// the per-(protein, sample) unique-peptide gate:
//   - charge filter [2] drops PEPTIDEAK z3 (150) -> P1/PEPTIDEAK/run1 = 100 (not 250),
//     and drops SHORTBBK z9 -> P3 keeps only SHORTAAK (1 canonical).
//   - missed-cleavage filter (max 0) drops PEPTKIDEAK (1 miss) -> P4 keeps only CLEANAK.
//   - P2 (ONEPEPTK), P3, P4 each fall below min_unique=2 after row filtering and are
//     dropped -- proving the filters apply before the unique gate. Only P1 survives.
#[test]
fn features2peptides_filter_pipeline_applies_per_row_before_unique_gate()
-> Result<(), Box<dyn Error>> {
    let (_tempdir, root) = temp_root()?;
    create_dir_all(&root)?;
    let parquet = root.join("peptides.filter.features.parquet");
    let output = root.join("peptides.filter.csv");

    write_qpx_rows(
        &parquet,
        &[
            QpxRow::new_with_charge("PEPTIDEAK", "run1", 100.0, 2, &["P1"]),
            QpxRow::new_with_charge("PEPTIDEAK", "run1", 150.0, 3, &["P1"]),
            QpxRow::new_with_charge("APEPTIDECK", "run1", 200.0, 2, &["P1"]),
            QpxRow::new_with_charge("PEPTIDEAK", "run2", 300.0, 2, &["P1"]),
            QpxRow::new_with_charge("APEPTIDECK", "run2", 400.0, 2, &["P1"]),
            QpxRow::new_with_charge("ONEPEPTK", "run1", 999.0, 2, &["P2"]),
            QpxRow::new_with_charge("SHORTAAK", "run1", 500.0, 2, &["P3"]),
            QpxRow::new_with_charge("SHORTBBK", "run1", 600.0, 9, &["P3"]),
            QpxRow::new_with_charge("PEPTKIDEAK", "run1", 700.0, 2, &["P4"]),
            QpxRow::new_with_charge("CLEANAK", "run1", 800.0, 2, &["P4"]),
        ],
    )?;

    let filter = PreprocessingFilterConfig {
        peptide: PeptideFilterConfig {
            allowed_charge_states: Some(vec![2]),
            max_missed_cleavages: Some(0),
            ..PeptideFilterConfig::default()
        },
        ..PreprocessingFilterConfig::default()
    };
    let mut config = default_peptides_config(parquet, output.clone());
    config.filter_pipeline = Some(filter);
    run_features_to_peptides(&config)?;

    let table = read_csv(&output)?;
    // Only P1 survives; charge filter cut PEPTIDEAK z3 so run1 = 100, not 250.
    assert_eq!(table.rows.len(), 4, "unexpected rows:\n{:#?}", table.rows);
    assert_peptide_cell(&table, "P1", "APEPTIDECK", "run1", 200.0)?;
    assert_peptide_cell(&table, "P1", "APEPTIDECK", "run2", 400.0)?;
    assert_peptide_cell(&table, "P1", "PEPTIDEAK", "run1", 100.0)?;
    assert_peptide_cell(&table, "P1", "PEPTIDEAK", "run2", 300.0)?;
    for dropped in ["P2", "P3", "P4"] {
        assert!(
            table
                .rows
                .iter()
                .all(|row| row.first().is_none_or(|value| value != dropped)),
            "{dropped} must be dropped: it falls below min_unique=2 after row filtering"
        );
    }
    Ok(())
}

// `exclude_sequence_patterns` filters during ingest, after the median
// pre-pass and before the per-protein unique gate. The pattern `^BPEPTIDE`
// excludes BPEPTIDEDK while two surviving canonical peptides pass min_unique=2.
#[test]
fn features2peptides_exclude_sequence_patterns_drops_matching_canonicals()
-> Result<(), Box<dyn Error>> {
    let (_tempdir, root) = temp_root()?;
    create_dir_all(&root)?;
    let parquet = root.join("peptides.exclude.features.parquet");
    write_qpx_rows(
        &parquet,
        &[
            QpxRow::new_with_charge("PEPTIDEAK", "run1", 100.0, 2, &["P1"]),
            QpxRow::new_with_charge("PEPTIDEAK", "run2", 300.0, 2, &["P1"]),
            QpxRow::new_with_charge("APEPTIDECK", "run1", 200.0, 2, &["P1"]),
            QpxRow::new_with_charge("APEPTIDECK", "run2", 400.0, 2, &["P1"]),
            QpxRow::new_with_charge("BPEPTIDEDK", "run1", 250.0, 2, &["P1"]),
            QpxRow::new_with_charge("BPEPTIDEDK", "run2", 350.0, 2, &["P1"]),
        ],
    )?;

    // Baseline: no exclusion, all three canonicals survive (3 x 2 samples).
    let base_out = root.join("exclude.base.csv");
    let mut base = default_peptides_config(parquet.clone(), base_out.clone());
    base.filter_pipeline = Some(PreprocessingFilterConfig::default());
    run_features_to_peptides(&base)?;
    assert_eq!(
        read_csv(&base_out)?.rows.len(),
        6,
        "baseline keeps 3 canonicals x 2 samples"
    );

    // Excluding `^BPEPTIDE` drops BPEPTIDEDK; P1 still has 2 canonicals.
    let out = root.join("exclude.set.csv");
    let mut config = default_peptides_config(parquet, out.clone());
    config.filter_pipeline = Some(PreprocessingFilterConfig {
        peptide: PeptideFilterConfig {
            exclude_sequence_patterns: vec!["^BPEPTIDE".to_string()],
            ..PeptideFilterConfig::default()
        },
        ..PreprocessingFilterConfig::default()
    });
    run_features_to_peptides(&config)?;

    let table = read_csv(&out)?;
    assert_eq!(
        table.rows.len(),
        4,
        "exclusion drops BPEPTIDEDK:\n{:#?}",
        table.rows
    );
    assert!(
        table
            .rows
            .iter()
            .all(|row| row.get(1).is_none_or(|value| value != "BPEPTIDEDK")),
        "BPEPTIDEDK must be excluded:\n{:#?}",
        table.rows
    );
    assert_peptide_cell(&table, "P1", "APEPTIDECK", "run1", 200.0)?;
    assert_peptide_cell(&table, "P1", "PEPTIDEAK", "run2", 300.0)?;
    Ok(())
}

// The quantile filter keeps intensities within inclusive bounds computed
// after the `min_unique` gate. NumPy linear quantiles at 0.2 and 0.8 give
// [180, 420] on the fixture, keeping 200, 300 and 400.
#[test]
fn features2peptides_quantile_filter_drops_out_of_bound_rows() -> Result<(), Box<dyn Error>> {
    let (_tempdir, root) = temp_root()?;
    create_dir_all(&root)?;
    let parquet = root.join("peptides.quantile.features.parquet");
    let output = root.join("peptides.quantile.csv");
    write_qpx_rows(
        &parquet,
        &[
            QpxRow::new_with_charge("PEPTIDEAK", "run1", 100.0, 2, &["P1"]),
            QpxRow::new_with_charge("PEPTIDEBK", "run1", 200.0, 2, &["P1"]),
            QpxRow::new_with_charge("PEPTIDECK", "run1", 300.0, 2, &["P1"]),
            QpxRow::new_with_charge("PEPTIDEDK", "run1", 400.0, 2, &["P1"]),
            QpxRow::new_with_charge("PEPTIDEEK", "run1", 500.0, 2, &["P1"]),
        ],
    )?;
    let mut config = default_peptides_config(parquet, output.clone());
    config.filter_pipeline = Some(PreprocessingFilterConfig {
        intensity: IntensityFilterConfig {
            quantile_lower: 0.2,
            quantile_upper: 0.8,
            ..IntensityFilterConfig::default()
        },
        ..PreprocessingFilterConfig::default()
    });
    run_features_to_peptides(&config)?;

    let table = read_csv(&output)?;
    assert_eq!(
        table.rows.len(),
        3,
        "quantile [0.2,0.8] keeps the middle three:\n{:#?}",
        table.rows
    );
    for kept in ["PEPTIDEBK", "PEPTIDECK", "PEPTIDEDK"] {
        assert!(
            table
                .rows
                .iter()
                .any(|row| row.get(1).is_some_and(|v| v == kept)),
            "{kept} (inside bounds) must be kept"
        );
    }
    for dropped in ["PEPTIDEAK", "PEPTIDEEK"] {
        assert!(
            table
                .rows
                .iter()
                .all(|row| row.get(1).is_none_or(|v| v != dropped)),
            "{dropped} (outside bounds) must be dropped:\n{:#?}",
            table.rows
        );
    }
    assert_peptide_cell(&table, "P1", "PEPTIDECK", "run1", 300.0)?;
    Ok(())
}

// The CV filter drops each sample/protein/peptide group whose sample
// standard deviation divided by its mean exceeds the threshold. Groups
// with a single measurement or non-positive mean pass.
//
// Fixture (one sample, run1, P1):
//   PEPTIDEAK: 3 measurements 100/120/140 -> mean 120, std 20 -> CV 0.16667 (low)
//   PEPTIDEBK: 2 measurements 10/990      -> CV 1.38593 (high)
//   PEPTIDECK: 1 measurement 300          -> CV NaN -> kept
// At cv_threshold=0.2 PEPTIDEBK is dropped; PEPTIDEAK (CV 0.167 <= 0.2) and
// PEPTIDECK (undefined CV) survive. The frozen peptide intensities from the
// former Python pipeline with normalization skipped are PEPTIDEAK = 360
// and PEPTIDECK = 300.
#[test]
fn features2peptides_cv_filter_drops_high_cv_canonical() -> Result<(), Box<dyn Error>> {
    let (_tempdir, root) = temp_root()?;
    create_dir_all(&root)?;
    let parquet = root.join("peptides.cv.features.parquet");
    let output = root.join("peptides.cv.csv");
    write_qpx_rows(
        &parquet,
        &[
            QpxRow::new_with_charge("PEPTIDEAK", "run1", 100.0, 2, &["P1"]),
            QpxRow::new_with_charge("PEPTIDEAK", "run1", 120.0, 3, &["P1"]),
            QpxRow::new_with_charge("PEPTIDEAK", "run1", 140.0, 4, &["P1"]),
            QpxRow::new_with_charge("PEPTIDEBK", "run1", 10.0, 2, &["P1"]),
            QpxRow::new_with_charge("PEPTIDEBK", "run1", 990.0, 3, &["P1"]),
            QpxRow::new_with_charge("PEPTIDECK", "run1", 300.0, 2, &["P1"]),
        ],
    )?;
    let mut config = default_peptides_config(parquet, output.clone());
    config.filter_pipeline = Some(PreprocessingFilterConfig {
        intensity: IntensityFilterConfig {
            cv_threshold: Some(0.2),
            ..IntensityFilterConfig::default()
        },
        ..PreprocessingFilterConfig::default()
    });
    run_features_to_peptides(&config)?;

    let table = read_csv(&output)?;
    assert_eq!(
        table.rows.len(),
        2,
        "CV 0.2 keeps the low-CV and single-measurement canonicals:\n{:#?}",
        table.rows
    );
    assert!(
        table
            .rows
            .iter()
            .all(|row| row.get(1).is_none_or(|value| value != "PEPTIDEBK")),
        "PEPTIDEBK (CV 1.386 > 0.2) must be dropped:\n{:#?}",
        table.rows
    );
    assert_peptide_cell(&table, "P1", "PEPTIDEAK", "run1", 360.0)?;
    assert_peptide_cell(&table, "P1", "PEPTIDECK", "run1", 300.0)?;
    Ok(())
}

// The CV pre-pass keys a group by its raw name, while ingest renames a mixed
// `CONTAM_<ACC>;<ACC>` group to `<ACC>`; the high-CV canonical must still drop.
#[test]
fn features2peptides_cv_filter_drops_high_cv_canonical_in_contaminant_twin_group()
-> Result<(), Box<dyn Error>> {
    let (_tempdir, root) = temp_root()?;
    create_dir_all(&root)?;
    let parquet = root.join("peptides.cv-twin.features.parquet");
    let output = root.join("peptides.cv-twin.csv");
    let group = ["CONTAM_P05787", "P05787"];
    write_qpx_rows(
        &parquet,
        &[
            QpxRow::new_with_charge("PEPTIDEAK", "run1", 100.0, 2, &group),
            QpxRow::new_with_charge("PEPTIDEAK", "run1", 120.0, 3, &group),
            QpxRow::new_with_charge("PEPTIDEAK", "run1", 140.0, 4, &group),
            QpxRow::new_with_charge("PEPTIDEBK", "run1", 10.0, 2, &group),
            QpxRow::new_with_charge("PEPTIDEBK", "run1", 990.0, 3, &group),
            QpxRow::new_with_charge("PEPTIDECK", "run1", 300.0, 2, &group),
        ],
    )?;
    let mut config = default_peptides_config(parquet, output.clone());
    config.filter_pipeline = Some(PreprocessingFilterConfig {
        intensity: IntensityFilterConfig {
            cv_threshold: Some(0.2),
            ..IntensityFilterConfig::default()
        },
        ..PreprocessingFilterConfig::default()
    });
    run_features_to_peptides(&config)?;

    let table = read_csv(&output)?;
    assert_eq!(
        table.rows.len(),
        2,
        "CV 0.2 drops PEPTIDEBK from the renamed twin group:\n{:#?}",
        table.rows
    );
    assert_peptide_cell(&table, "P05787", "PEPTIDEAK", "run1", 360.0)?;
    assert_peptide_cell(&table, "P05787", "PEPTIDECK", "run1", 300.0)?;
    Ok(())
}

// The CV check rounds to f32 before comparing with the threshold. In the
// former Python pipeline's reference, BOUNDARYAK survived with a float32
// CV of 0.19999966, just below the cutoff of 0.2.
#[test]
fn features2peptides_cv_filter_float32_boundary_keep() -> Result<(), Box<dyn Error>> {
    let (_tempdir, root) = temp_root()?;
    create_dir_all(&root)?;
    let parquet = root.join("peptides.cvboundary.features.parquet");
    let output = root.join("peptides.cvboundary.csv");
    write_qpx_rows(
        &parquet,
        &[
            // float32 CV of this triple == 0.19999969 (< 0.2): kept.
            QpxRow::new_with_charge("BOUNDARYAK", "run1", 128.701_7, 2, &["P1"]),
            QpxRow::new_with_charge("BOUNDARYAK", "run1", 128.769_46, 3, &["P1"]),
            QpxRow::new_with_charge("BOUNDARYAK", "run1", 179.152_4, 4, &["P1"]),
            // Second low-CV canonical so P1 clears min_unique=2.
            QpxRow::new_with_charge("STABLEAAK", "run1", 500.0, 2, &["P1"]),
            QpxRow::new_with_charge("STABLEAAK", "run1", 505.0, 3, &["P1"]),
        ],
    )?;
    let mut config = default_peptides_config(parquet, output.clone());
    config.filter_pipeline = Some(PreprocessingFilterConfig {
        intensity: IntensityFilterConfig {
            cv_threshold: Some(0.2),
            ..IntensityFilterConfig::default()
        },
        ..PreprocessingFilterConfig::default()
    });
    run_features_to_peptides(&config)?;

    let table = read_csv(&output)?;
    assert_eq!(
        table.rows.len(),
        2,
        "the boundary canonical (CV 0.19999969 < 0.2) must be kept:\n{:#?}",
        table.rows
    );
    assert!(
        table
            .rows
            .iter()
            .any(|row| row.get(1).is_some_and(|value| value == "BOUNDARYAK")),
        "BOUNDARYAK must survive the float32 CV comparison:\n{:#?}",
        table.rows
    );
    // Compare the sum of the three f32 intensities with f32 tolerance.
    let summed = peptide_norm_intensity(&table, "P1", "BOUNDARYAK", "run1")?;
    let expected = f64::from(128.701_7_f32) + f64::from(128.769_46_f32) + f64::from(179.152_4_f32);
    assert!(
        (summed - expected).abs() / expected.abs() <= 2.5e-7,
        "BOUNDARYAK sum {summed} must match {expected} to f32 tolerance"
    );
    Ok(())
}

// The CV filter runs before quantile filtering, so the quantile bounds
// use only CV survivors.
//
// Fixture (one sample, run1, P1):
//   PEPTIDEAK: 100/120 -> CV 0.1178 (kept at cv=0.5)
//   PEPTIDEBK: 10/5000 -> CV 1.40 (dropped at cv=0.5)
//   PEPTIDECK: 300 ; PEPTIDEDK: 400 (single, CV NaN -> kept)
// After CV the surviving rows are {100, 120, 300, 400}. numpy linear quantile
// [0.1, 0.9] over those four -> bounds [106, 370], so 100 (<106) and 400 (>370)
// are dropped. Survivors: PEPTIDEAK=120 (only the 120 row), PEPTIDECK=300.
//
// The two surviving cells are frozen from the former Python pipeline.
#[test]
fn features2peptides_cv_then_quantile_share_buffer() -> Result<(), Box<dyn Error>> {
    let (_tempdir, root) = temp_root()?;
    create_dir_all(&root)?;
    let parquet = root.join("peptides.cvquant.features.parquet");
    let output = root.join("peptides.cvquant.csv");
    write_qpx_rows(
        &parquet,
        &[
            QpxRow::new_with_charge("PEPTIDEAK", "run1", 100.0, 2, &["P1"]),
            QpxRow::new_with_charge("PEPTIDEAK", "run1", 120.0, 3, &["P1"]),
            QpxRow::new_with_charge("PEPTIDEBK", "run1", 10.0, 2, &["P1"]),
            QpxRow::new_with_charge("PEPTIDEBK", "run1", 5000.0, 3, &["P1"]),
            QpxRow::new_with_charge("PEPTIDECK", "run1", 300.0, 2, &["P1"]),
            QpxRow::new_with_charge("PEPTIDEDK", "run1", 400.0, 2, &["P1"]),
        ],
    )?;
    let mut config = default_peptides_config(parquet, output.clone());
    config.filter_pipeline = Some(PreprocessingFilterConfig {
        intensity: IntensityFilterConfig {
            cv_threshold: Some(0.5),
            quantile_lower: 0.1,
            quantile_upper: 0.9,
            ..IntensityFilterConfig::default()
        },
        ..PreprocessingFilterConfig::default()
    });
    run_features_to_peptides(&config)?;

    let table = read_csv(&output)?;
    assert_eq!(
        table.rows.len(),
        2,
        "CV(0.5) then quantile [0.1,0.9] over post-CV survivors:\n{:#?}",
        table.rows
    );
    assert_peptide_cell(&table, "P1", "PEPTIDEAK", "run1", 120.0)?;
    assert_peptide_cell(&table, "P1", "PEPTIDECK", "run1", 300.0)?;
    Ok(())
}

// CV is computed before the per-row peptide filters (charge/length/modification/
// missed cleavage), so rows later excluded by charge still feed the CV.
//
// Fixture (one sample, run1, P1): PEPTIDEAK has charge2(100) and charge9(5000) ->
// CV 1.371 over both rows. With cv_threshold=0.5 AND allowed_charge_states=[2],
// the CV pre-pass (which precedes the charge filter) sees both charges and drops
// PEPTIDEAK entirely. PEPTIDECK (300) and PEPTIDEDK (400) survive with one
// measurement each, as in the frozen reference from the former Python
// pipeline. Reversing the filters would keep PEPTIDEAK as well.
#[test]
fn features2peptides_cv_precedes_charge_filter() -> Result<(), Box<dyn Error>> {
    let (_tempdir, root) = temp_root()?;
    create_dir_all(&root)?;
    let parquet = root.join("peptides.cvcharge.features.parquet");
    let output = root.join("peptides.cvcharge.csv");
    write_qpx_rows(
        &parquet,
        &[
            QpxRow::new_with_charge("PEPTIDEAK", "run1", 100.0, 2, &["P1"]),
            QpxRow::new_with_charge("PEPTIDEAK", "run1", 5000.0, 9, &["P1"]),
            QpxRow::new_with_charge("PEPTIDECK", "run1", 300.0, 2, &["P1"]),
            QpxRow::new_with_charge("PEPTIDEDK", "run1", 400.0, 2, &["P1"]),
        ],
    )?;
    let mut config = default_peptides_config(parquet, output.clone());
    config.filter_pipeline = Some(PreprocessingFilterConfig {
        intensity: IntensityFilterConfig {
            cv_threshold: Some(0.5),
            ..IntensityFilterConfig::default()
        },
        peptide: PeptideFilterConfig {
            allowed_charge_states: Some(vec![2]),
            ..PeptideFilterConfig::default()
        },
        ..PreprocessingFilterConfig::default()
    });
    run_features_to_peptides(&config)?;

    let table = read_csv(&output)?;
    assert_eq!(
        table.rows.len(),
        2,
        "CV (seeing the charge-9 row) drops PEPTIDEAK before the charge filter:\n{:#?}",
        table.rows
    );
    assert!(
        table
            .rows
            .iter()
            .all(|row| row.get(1).is_none_or(|value| value != "PEPTIDEAK")),
        "PEPTIDEAK must be dropped by CV (which precedes the charge filter):\n{:#?}",
        table.rows
    );
    assert_peptide_cell(&table, "P1", "PEPTIDECK", "run1", 300.0)?;
    assert_peptide_cell(&table, "P1", "PEPTIDEDK", "run1", 400.0)?;
    Ok(())
}

// The replicate agreement filter operates within one sample, so a cutoff
// above one removes all rows. The frozen reference from the former Python
// pipeline is a header-only CSV.
#[test]
fn features2peptides_replicate_agreement_empties_output() -> Result<(), Box<dyn Error>> {
    let (_tempdir, root) = temp_root()?;
    create_dir_all(&root)?;
    let parquet = root.join("peptides.rep.features.parquet");
    let output = root.join("peptides.rep.csv");
    write_qpx_rows(
        &parquet,
        &[
            QpxRow::new_with_charge("PEPTIDEAK", "run1", 100.0, 2, &["P1"]),
            QpxRow::new_with_charge("PEPTIDEAK", "run1", 120.0, 3, &["P1"]),
            QpxRow::new_with_charge("PEPTIDEBK", "run1", 200.0, 2, &["P1"]),
            QpxRow::new_with_charge("PEPTIDECK", "run1", 300.0, 2, &["P1"]),
        ],
    )?;
    let mut config = default_peptides_config(parquet, output.clone());
    config.filter_pipeline = Some(PreprocessingFilterConfig {
        intensity: IntensityFilterConfig {
            min_replicate_agreement: 2,
            ..IntensityFilterConfig::default()
        },
        ..PreprocessingFilterConfig::default()
    });
    run_features_to_peptides(&config)?;

    let table = read_csv(&output)?;
    assert!(
        table.rows.is_empty(),
        "min_replicate_agreement=2 must empty the output (per-sample nunique==1):\n{:#?}",
        table.rows
    );
    // Write the header even when no rows survive.
    assert_eq!(
        table.headers,
        vec![
            "ProteinName",
            "PeptideCanonical",
            "SampleID",
            "BioReplicate",
            "Condition",
            "NormIntensity"
        ]
    );
    Ok(())
}

// `--keep-shared-peptides` bypasses the default per-protein `min_unique`
// gate. The filter configuration's `min_unique_peptides` still applies.
// P2 has one canonical and is dropped. P1 has two canonicals and survives.
#[test]
fn features2peptides_keep_shared_still_applies_min_peptide_filter() -> Result<(), Box<dyn Error>> {
    let (_tempdir, root) = temp_root()?;
    create_dir_all(&root)?;
    let parquet = root.join("peptides.keepshared.features.parquet");
    let output = root.join("peptides.keepshared.csv");
    write_qpx_rows(
        &parquet,
        &[
            QpxRow::new_with_charge("APEPTIDEAK", "run1", 100.0, 2, &["P1"]),
            QpxRow::new_with_charge("BPEPTIDEBK", "run1", 200.0, 2, &["P1"]),
            QpxRow::new_with_charge("CPEPTIDECK", "run1", 300.0, 2, &["P2"]),
        ],
    )?;
    let mut config = default_peptides_config(parquet, output.clone());
    config.keep_shared_peptides = true;
    // Default protein.min_unique_peptides = 2, so MinPeptideFilter still runs.
    config.filter_pipeline = Some(PreprocessingFilterConfig::default());
    run_features_to_peptides(&config)?;

    let table = read_csv(&output)?;
    assert_eq!(
        table.rows.len(),
        2,
        "P2 (one canonical) must be dropped by MinPeptideFilter:\n{:#?}",
        table.rows
    );
    assert!(
        table
            .rows
            .iter()
            .all(|row| row.first().is_none_or(|v| v != "P2")),
        "P2 must be removed even with keep-shared on:\n{:#?}",
        table.rows
    );
    assert_peptide_cell(&table, "P1", "APEPTIDEAK", "run1", 100.0)?;
    assert_peptide_cell(&table, "P1", "BPEPTIDEBK", "run1", 200.0)?;
    Ok(())
}

// `--keep-shared-peptides` includes shared peptides in the globalmedian
// pre-pass. The high-intensity SHAREDPEPTIDEK shifts the median in each
// sample. Frozen values from the former Python pipeline use keep-shared,
// min_unique=2, run median and sample globalmedian. For example,
// P1/APEPTIDECK/run1 is 342.857 with shared peptides instead of 346.341
// when they are excluded from the median.
#[test]
fn features2peptides_keep_shared_median_includes_shared_peptides() -> Result<(), Box<dyn Error>> {
    let (_tempdir, root) = temp_root()?;
    create_dir_all(&root)?;
    let parquet = root.join("peptides.keepshared.median.features.parquet");
    let output = root.join("peptides.keepshared.median.csv");
    write_qpx_rows(
        &parquet,
        &[
            // run1: P1 uniques
            QpxRow::new("PEPTIDEAAK", "run1", 100.0, &["P1"]),
            QpxRow::new("APEPTIDECK", "run1", 200.0, &["P1"]),
            QpxRow::new("KPEPTIDEMK", "run1", 300.0, &["P1"]),
            // run1: P2 uniques
            QpxRow::new("DPEPTIDEFK", "run1", 110.0, &["P2"]),
            QpxRow::new("EPEPTIDEGK", "run1", 210.0, &["P2"]),
            QpxRow::new("FPEPTIDEHK", "run1", 310.0, &["P2"]),
            // run1: shared peptide moves the per-sample median
            QpxRow::new_shared("SHAREDPEPTIDEK", "run1", 5000.0, &["P1", "P2"]),
            // run2: P1 uniques
            QpxRow::new("PEPTIDEAAK", "run2", 400.0, &["P1"]),
            QpxRow::new("APEPTIDECK", "run2", 500.0, &["P1"]),
            QpxRow::new("KPEPTIDEMK", "run2", 600.0, &["P1"]),
            // run2: P2 uniques
            QpxRow::new("DPEPTIDEFK", "run2", 410.0, &["P2"]),
            QpxRow::new("EPEPTIDEGK", "run2", 510.0, &["P2"]),
            QpxRow::new("FPEPTIDEHK", "run2", 610.0, &["P2"]),
            // run2: shared peptide
            QpxRow::new_shared("SHAREDPEPTIDEK", "run2", 8000.0, &["P1", "P2"]),
        ],
    )?;
    let mut config = default_peptides_config(parquet, output.clone());
    config.keep_shared_peptides = true;
    // Exercise the globalmedian sample-normalization median pre-pass.
    config.skip_normalization = false;
    config.run_normalization = "median".to_owned();
    config.sample_normalization = "globalmedian".to_owned();
    run_features_to_peptides(&config)?;

    let table = read_csv(&output)?;
    // Frozen unique-peptide values with the shared peptide in the median
    // pre-pass.
    assert_peptide_cell(&table, "P1", "PEPTIDEAAK", "run1", 171.42857142857142)?;
    assert_peptide_cell(&table, "P1", "APEPTIDECK", "run1", 342.85714285714283)?;
    assert_peptide_cell(&table, "P1", "KPEPTIDEMK", "run1", 514.2857142857142)?;
    assert_peptide_cell(&table, "P2", "DPEPTIDEFK", "run1", 188.57142857142856)?;
    assert_peptide_cell(&table, "P2", "EPEPTIDEGK", "run1", 360.0)?;
    assert_peptide_cell(&table, "P2", "FPEPTIDEHK", "run1", 531.4285714285714)?;
    assert_peptide_cell(&table, "P1", "PEPTIDEAAK", "run2", 282.3529411764706)?;
    assert_peptide_cell(&table, "P1", "APEPTIDECK", "run2", 352.94117647058823)?;
    assert_peptide_cell(&table, "P1", "KPEPTIDEMK", "run2", 423.5294117647059)?;
    assert_peptide_cell(&table, "P2", "DPEPTIDEFK", "run2", 289.4117647058824)?;
    assert_peptide_cell(&table, "P2", "EPEPTIDEGK", "run2", 360.0)?;
    assert_peptide_cell(&table, "P2", "FPEPTIDEHK", "run2", 430.5882352941177)?;
    // The shared peptide itself survives (kept) and carries the joined name.
    assert_peptide_cell(&table, "P1;P2", "SHAREDPEPTIDEK", "run1", 8571.42857142857)?;
    assert_peptide_cell(&table, "P1;P2", "SHAREDPEPTIDEK", "run2", 5647.058823529412)?;
    Ok(())
}

// Razor `remove` drops canonical peptides assigned to multiple protein
// groups in one sample. RAZORSHAREDK maps to the groups P1 and P2.
//
// Fixture (one sample, run1, `--keep-shared-peptides` so the shared peptide is
// not dropped by the unique gate before razor runs):
//   P1 anchors ANCHORPONEK(200)/ANCHORPTWOK(210); P2 anchors ANCHORQONEK(300)/
//   ANCHORQTWOK(310); RAZORSHAREDK shared as [P1](500) + [P2](505).
// The razor block isolation (min_unique_peptides=0, no
// contaminant/decoy removal) keeps the anchors and exercises only razor.
//
// With shared peptides kept and normalization skipped, the frozen
// `razor=remove` reference from the former Python pipeline contains the
// four anchor rows. Within this test, `remove` drops only the razor rows
// from the `keep` output.
fn razor_filter_pipeline(handling: &str) -> PreprocessingFilterConfig {
    PreprocessingFilterConfig {
        protein: ProteinFilterConfig {
            // Isolate razor: no unique/peptide-count gate, no contaminant or
            // decoy removal, so the only protein-level effect is razor handling.
            min_unique_peptides: 0,
            remove_contaminants: false,
            remove_decoys: false,
            razor_peptide_handling: handling.to_owned(),
            ..ProteinFilterConfig::default()
        },
        ..PreprocessingFilterConfig::default()
    }
}

#[test]
fn features2peptides_razor_remove_drops_only_the_razor_peptide() -> Result<(), Box<dyn Error>> {
    let (_tempdir, root) = temp_root()?;
    create_dir_all(&root)?;
    let parquet = root.join("peptides.razor.features.parquet");
    write_qpx_rows(
        &parquet,
        &[
            QpxRow::new("ANCHORPONEK", "run1", 200.0, &["P1"]),
            QpxRow::new("ANCHORPTWOK", "run1", 210.0, &["P1"]),
            QpxRow::new("ANCHORQONEK", "run1", 300.0, &["P2"]),
            QpxRow::new("ANCHORQTWOK", "run1", 310.0, &["P2"]),
            // RAZORSHAREDK maps to P1 in one row and P2 in another -> razor.
            QpxRow::new("RAZORSHAREDK", "run1", 500.0, &["P1"]),
            QpxRow::new("RAZORSHAREDK", "run1", 505.0, &["P2"]),
        ],
    )?;

    // razor=keep: the razor peptide survives under both proteins (no-op filter).
    let keep_out = root.join("razor.keep.csv");
    let mut keep = default_peptides_config(parquet.clone(), keep_out.clone());
    keep.keep_shared_peptides = true;
    keep.filter_pipeline = Some(razor_filter_pipeline("keep"));
    run_features_to_peptides(&keep)?;
    let keep_table = read_csv(&keep_out)?;
    assert_eq!(
        keep_table.rows.len(),
        6,
        "razor=keep keeps 4 anchors + 2 razor cells:\n{:#?}",
        keep_table.rows
    );
    // Both razor cells present under razor=keep (non-vacuity vs remove).
    assert_peptide_cell(&keep_table, "P1", "RAZORSHAREDK", "run1", 500.0)?;
    assert_peptide_cell(&keep_table, "P2", "RAZORSHAREDK", "run1", 505.0)?;

    // razor=remove: the razor peptide is dropped from BOTH proteins.
    let remove_out = root.join("razor.remove.csv");
    let mut remove = default_peptides_config(parquet, remove_out.clone());
    remove.keep_shared_peptides = true;
    remove.filter_pipeline = Some(razor_filter_pipeline("remove"));
    run_features_to_peptides(&remove)?;
    let remove_table = read_csv(&remove_out)?;
    assert_eq!(
        remove_table.rows.len(),
        4,
        "razor=remove drops both RAZORSHAREDK cells, leaving 4 anchors:\n{:#?}",
        remove_table.rows
    );
    assert!(
        remove_table
            .rows
            .iter()
            .all(|row| row.get(1).is_none_or(|value| value != "RAZORSHAREDK")),
        "RAZORSHAREDK must be removed from every protein:\n{:#?}",
        remove_table.rows
    );
    // The four anchor cells are untouched by razor removal (cell-for-cell).
    assert_peptide_cell(&remove_table, "P1", "ANCHORPONEK", "run1", 200.0)?;
    assert_peptide_cell(&remove_table, "P1", "ANCHORPTWOK", "run1", 210.0)?;
    assert_peptide_cell(&remove_table, "P2", "ANCHORQONEK", "run1", 300.0)?;
    assert_peptide_cell(&remove_table, "P2", "ANCHORQTWOK", "run1", 310.0)?;

    // razor=remove is exactly razor=keep minus the razor peptide: every remove
    // row appears verbatim in keep, and the only keep rows absent from remove are
    // the RAZORSHAREDK cells.
    assert!(
        remove_table
            .rows
            .iter()
            .all(|row| keep_table.rows.contains(row)),
        "every razor=remove row must appear in razor=keep (anchors untouched)"
    );
    let only_in_keep = keep_table
        .rows
        .iter()
        .filter(|row| !remove_table.rows.contains(row))
        .collect::<Vec<_>>();
    assert!(
        only_in_keep
            .iter()
            .all(|row| row.get(1).is_some_and(|value| value == "RAZORSHAREDK")),
        "the only keep-minus-remove rows must be the razor peptide:\n{only_in_keep:#?}"
    );
    Ok(())
}

// Razor `assign_to_top` chooses the protein with the most unique canonical
// peptides in the sample, using first appearance in Parquet order to break
// ties. `PeptideExport.push` records that order before materialization.
//
// Frozen expectations from the former Python pipeline with shared peptides
// kept, normalization skipped and no other filters:
//   * Fixture A: PY appears first and keeps SHAREDXYK in a two-anchor tie.
//   * Fixture B: PX appears first and keeps SHAREDXYK. Its intensity is
//     999, compared with 500 for PY.
//   * PA keeps SHAREDABK in both fixtures because it has four unique anchors
//     and PB has two, even though PB has the higher razor intensity.
// Each fixture drops two losing razor rows.

/// Tie razor `SHAREDXYK` plus non-tie control `SHAREDABK`, parameterised by which
/// of PX/PY appears first so the same builder produces fixtures A and B. `py_first`
/// true = fixture A (PY before PX -> PY wins); false = fixture B (PX before PY,
/// PX intensity higher -> PX wins).
fn assign_to_top_rows(py_first: bool) -> Vec<QpxRow<'static>> {
    // PX/PY each carry 2 unique anchor canonicals -> SHAREDXYK is a true tie.
    let anchors = [
        QpxRow::new("PXANCHORONEK", "run1", 100.0, &["PX"]),
        QpxRow::new("PXANCHORTWOK", "run1", 110.0, &["PX"]),
        QpxRow::new("PYANCHORONEK", "run1", 120.0, &["PY"]),
        QpxRow::new("PYANCHORTWOK", "run1", 130.0, &["PY"]),
        // PA has 4 unique anchors, PB only 2 -> SHAREDABK is a non-tie (PA wins).
        QpxRow::new("PAANCHORONEK", "run1", 200.0, &["PA"]),
        QpxRow::new("PAANCHORTWOK", "run1", 210.0, &["PA"]),
        QpxRow::new("PAANCHORTREK", "run1", 220.0, &["PA"]),
        QpxRow::new("PAANCHORFORK", "run1", 230.0, &["PA"]),
        QpxRow::new("PBANCHORONEK", "run1", 300.0, &["PB"]),
        QpxRow::new("PBANCHORTWOK", "run1", 310.0, &["PB"]),
    ];
    // The tie razor rows, ordered so the winner is decided purely by row order.
    let shared_xy = if py_first {
        [
            QpxRow::new("SHAREDXYK", "run1", 500.0, &["PY"]),
            QpxRow::new("SHAREDXYK", "run1", 505.0, &["PX"]),
        ]
    } else {
        // PX first AND higher intensity (999) -> still PX, proving order beats
        // intensity.
        [
            QpxRow::new("SHAREDXYK", "run1", 999.0, &["PX"]),
            QpxRow::new("SHAREDXYK", "run1", 500.0, &["PY"]),
        ]
    };
    // Non-tie razor: PB has the HIGHER intensity (800) but fewer unique peptides,
    // so PA (4 unique) wins on count.
    let shared_ab = [
        QpxRow::new("SHAREDABK", "run1", 400.0, &["PA"]),
        QpxRow::new("SHAREDABK", "run1", 800.0, &["PB"]),
    ];
    anchors
        .into_iter()
        .chain(shared_xy)
        .chain(shared_ab)
        .collect()
}

/// Run `assign_to_top` over the parameterised fixture and return the long table.
fn run_assign_to_top(root: &Path, tag: &str, py_first: bool) -> Result<CsvTable, Box<dyn Error>> {
    let parquet = root.join(format!("assign.{tag}.features.parquet"));
    write_qpx_rows(&parquet, &assign_to_top_rows(py_first))?;
    let out = root.join(format!("assign.{tag}.csv"));
    let mut config = default_peptides_config(parquet, out.clone());
    config.keep_shared_peptides = true;
    config.filter_pipeline = Some(razor_filter_pipeline("assign_to_top"));
    run_features_to_peptides(&config)?;
    read_csv(&out)
}

/// Look up which `ProteinName` keeps a given razor canonical, asserting exactly
/// one survives (assign_to_top collapses a razor peptide to a single protein).
fn razor_winner(table: &CsvTable, peptide: &str) -> Result<String, Box<dyn Error>> {
    let protein_idx = table
        .headers
        .iter()
        .position(|header| header == "ProteinName")
        .ok_or_else(|| -> Box<dyn Error> { "ProteinName column missing".into() })?;
    let peptide_idx = table
        .headers
        .iter()
        .position(|header| header == "PeptideCanonical")
        .ok_or_else(|| -> Box<dyn Error> { "PeptideCanonical column missing".into() })?;
    let winners = table
        .rows
        .iter()
        .filter(|row| row.get(peptide_idx).is_some_and(|value| value == peptide))
        .filter_map(|row| row.get(protein_idx).cloned())
        .collect::<Vec<_>>();
    assert_eq!(
        winners.len(),
        1,
        "razor peptide {peptide} must survive under exactly one protein, got {winners:?}"
    );
    Ok(winners[0].clone())
}

#[test]
fn features2peptides_razor_assign_to_top_flips_winner_on_row_order() -> Result<(), Box<dyn Error>> {
    let (_tempdir, root) = temp_root()?;
    create_dir_all(&root)?;

    // Fixture A: PY row precedes PX -> the tied razor goes to PY.
    let table_a = run_assign_to_top(&root, "a", true)?;
    // Fixture B: PX row precedes PY (and is louder) -> the winner flips to PX,
    // locking the tie-break to first-appearance order rather than intensity.
    let table_b = run_assign_to_top(&root, "b", false)?;

    // 10 anchors + 1 surviving tie row + 1 surviving non-tie row = 12 rows each.
    assert_eq!(
        table_a.rows.len(),
        12,
        "fixture A keeps 10 anchors + 2 razor winners:\n{:#?}",
        table_a.rows
    );
    assert_eq!(
        table_b.rows.len(),
        12,
        "fixture B keeps 10 anchors + 2 razor winners:\n{:#?}",
        table_b.rows
    );

    // Core assertion: the tie peptide's winner flips with row order.
    assert_eq!(
        razor_winner(&table_a, "SHAREDXYK")?,
        "PY",
        "fixture A: PY appears first, so PY must win the tie"
    );
    assert_eq!(
        razor_winner(&table_b, "SHAREDXYK")?,
        "PX",
        "fixture B: PX appears first, so the winner must flip to PX"
    );

    // Non-tie control: PA (4 unique) beats PB (2 unique) in BOTH fixtures, even
    // though PB's razor row carries the higher intensity -> count, not strength.
    assert_eq!(razor_winner(&table_a, "SHAREDABK")?, "PA");
    assert_eq!(razor_winner(&table_b, "SHAREDABK")?, "PA");

    // Each winner retains its own intensity.
    assert_peptide_cell(&table_a, "PY", "SHAREDXYK", "run1", 500.0)?;
    assert_peptide_cell(&table_b, "PX", "SHAREDXYK", "run1", 999.0)?;
    assert_peptide_cell(&table_a, "PA", "SHAREDABK", "run1", 400.0)?;
    assert_peptide_cell(&table_b, "PA", "SHAREDABK", "run1", 400.0)?;

    // The losing proteins keep their own (non-razor) anchors untouched: PX still
    // has its anchors in fixture A, PY in fixture B, PB in both.
    assert_peptide_cell(&table_a, "PX", "PXANCHORONEK", "run1", 100.0)?;
    assert_peptide_cell(&table_b, "PY", "PYANCHORONEK", "run1", 120.0)?;
    assert_peptide_cell(&table_a, "PB", "PBANCHORONEK", "run1", 300.0)?;

    Ok(())
}
