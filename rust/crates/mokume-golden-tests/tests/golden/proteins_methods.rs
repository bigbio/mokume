use super::*;

#[test]
fn features2proteins_sums_charge_states_per_sample() -> Result<(), Box<dyn Error>> {
    let (_tempdir, root) = temp_root()?;
    create_dir_all(&root)?;
    let parquet = root.join("charge_states.features.parquet");
    let sdrf = root.join("charge_states.sdrf.tsv");
    let output = root.join("charge_states.protein.csv");

    write_qpx_rows(
        &parquet,
        &[
            QpxRow::new_with_charge("PEPTIDEAR", "run1.raw", 101.0, 2, &["P25"]),
            QpxRow::new_with_charge("PEPTIDEAR", "run1.raw", 302.0, 3, &["P25"]),
            QpxRow::new("PEPTIDEBR", "run1.raw", 203.0, &["P25"]),
        ],
    )?;
    write_synthetic_sdrf(&sdrf)?;

    let config = default_sum_config(parquet, sdrf, output.clone());
    run_features_to_proteins(&config)?;

    let table = read_csv(&output)?;
    assert_numeric_cell_close(&table, "P25", "sample-1", 606.0);
    Ok(())
}

#[test]
fn features2proteins_min_unique_counts_canonical_peptides() -> Result<(), Box<dyn Error>> {
    let (_tempdir, root) = temp_root()?;
    create_dir_all(&root)?;
    let parquet = root.join("canonical_min_unique.features.parquet");
    let sdrf = root.join("canonical_min_unique.sdrf.tsv");
    let output = root.join("canonical_min_unique.protein.csv");

    write_qpx_rows(
        &parquet,
        &[
            QpxRow::new_with_charge("PEPTIDEAR", "run1.raw", 101.0, 2, &["P26"]),
            QpxRow::new_with_charge("PEPTIDEAR", "run1.raw", 302.0, 3, &["P26"]),
        ],
    )?;
    write_synthetic_sdrf(&sdrf)?;

    let config = default_sum_config(parquet, sdrf, output.clone());
    run_features_to_proteins(&config)?;

    let table = read_csv(&output)?;
    assert!(
        table.rows.is_empty(),
        "one canonical peptide with multiple charge states must not satisfy min_unique=2"
    );
    Ok(())
}

#[test]
fn features2proteins_default_min_unique_keeps_one_peptide_proteins() -> Result<(), Box<dyn Error>> {
    let (_tempdir, root) = temp_root()?;
    create_dir_all(&root)?;
    let parquet = root.join("default_min_unique.features.parquet");
    let sdrf = root.join("default_min_unique.sdrf.tsv");
    write_qpx_rows(
        &parquet,
        &[
            QpxRow::new_with_charge("PEPTIDEAR", "run1.raw", 101.0, 2, &["P26"]),
            QpxRow::new_with_charge("PEPTIDEAR", "run1.raw", 302.0, 3, &["P26"]),
            QpxRow::new("PEPTIDEBR", "run1.raw", 203.0, &["P27"]),
            QpxRow::new("PEPTIDECR", "run1.raw", 204.0, &["P27"]),
        ],
    )?;
    write_synthetic_sdrf(&sdrf)?;

    // The default (0) and 1 keep the one-peptide P26; an explicit 2 drops it.
    for (min_unique, expected) in [
        (
            FilterConfig::default().min_unique_peptides,
            &["P26", "P27"][..],
        ),
        (1, &["P26", "P27"][..]),
        (2, &["P27"][..]),
    ] {
        let output = root.join(format!("default_min_unique.{min_unique}.csv"));
        let mut config = default_sum_config(parquet.clone(), sdrf.clone(), output.clone());
        config.filtering.min_unique_peptides = min_unique;
        run_features_to_proteins(&config)?;
        let table = read_csv(&output)?;
        let mut names = table
            .rows
            .iter()
            .filter_map(|row| row.first().cloned())
            .collect::<Vec<_>>();
        names.sort();
        names.dedup();
        assert_eq!(names, expected, "min_unique={min_unique}");
    }
    assert_eq!(FilterConfig::default().min_unique_peptides, 0);
    Ok(())
}

#[test]
fn features2proteins_extra_quant_methods_match_synthetic_oracles() -> Result<(), Box<dyn Error>> {
    let topn = run_synthetic_quantification(QuantMethod::TopN, 2)?;
    assert_numeric_cell_close(&topn, "P1", "sample-1", 175.0);
    assert_numeric_cell_close(&topn, "P3", "sample-1", 800.0);
    assert_numeric_cell_close(&topn, "P4A;P4B", "sample-1", 15.0);

    let abd = run_synthetic_quantification(QuantMethod::Abd, 3)?;
    assert_numeric_cell_close(
        &abd,
        "P1",
        "sample-1",
        (150.0_f64.log2() + 200.0_f64.log2()) / 2.0,
    );
    assert_numeric_cell_close(
        &abd,
        "P3",
        "sample-1",
        (700.0_f64.log2() + 900.0_f64.log2()) / 2.0,
    );

    let intensity = run_synthetic_quantification(QuantMethod::Intensity, 3)?;
    assert_numeric_cell_close(&intensity, "P1", "sample-1", 350.0);
    assert_numeric_cell_close(&intensity, "P4A;P4B", "sample-1", 30.0);

    let peptide_count = run_synthetic_quantification(QuantMethod::PeptideCount, 3)?;
    assert_numeric_cell_close(&peptide_count, "P1", "sample-1", 2.0);
    assert_numeric_cell_close(&peptide_count, "P3", "sample-1", 2.0);
    assert_numeric_cell_close(&peptide_count, "P4A;P4B", "sample-1", 2.0);

    let pibaq = run_synthetic_quantification(QuantMethod::Pibaq, 3)?;
    assert_numeric_cell_close(&pibaq, "P1", "sample-1", 3450.0);
    assert_numeric_cell_close(&pibaq, "P1", "sample-2", 100.0);
    assert_numeric_cell_close(&pibaq, "P2", "sample-1", 500.0);
    assert_numeric_cell_close(&pibaq, "P3", "sample-1", 800.0);
    // P4A/P4B have no unique anchors, so their shared signal is split once.
    assert_numeric_cell_close(&pibaq, "P4A", "sample-1", 7.5);
    assert_numeric_cell_close(&pibaq, "P4B", "sample-1", 7.5);
    Ok(())
}

#[test]
fn features2proteins_collapses_charges_into_canonical_before_rollup() -> Result<(), Box<dyn Error>>
{
    // PEPTIDEK canonical = max(100, 80) [z2] + 40 [z3] = 140; ANOTHERK = 30.
    // Sum is unchanged by the collapse (associative); the other methods diverge
    // from a per-(peptidoform, charge) rollup. Expected values are frozen
    // from the former Python pipeline.
    let sum = run_canonical_collapse_quantification(QuantMethod::Sum, 3)?;
    assert_numeric_cell_close(&sum, "P50", "sample-1", 170.0);

    let median = run_canonical_collapse_quantification(QuantMethod::Median, 3)?;
    assert_numeric_cell_close(&median, "P50", "sample-1", 85.0);

    let top1 = run_canonical_collapse_quantification(QuantMethod::TopN, 1)?;
    assert_numeric_cell_close(&top1, "P50", "sample-1", 140.0);

    let top2 = run_canonical_collapse_quantification(QuantMethod::TopN, 2)?;
    assert_numeric_cell_close(&top2, "P50", "sample-1", 85.0);

    let abd = run_canonical_collapse_quantification(QuantMethod::Abd, 3)?;
    assert_numeric_cell_close(
        &abd,
        "P50",
        "sample-1",
        (140.0_f64.log2() + 30.0_f64.log2()) / 2.0,
    );

    let peptide_count = run_canonical_collapse_quantification(QuantMethod::PeptideCount, 3)?;
    assert_numeric_cell_close(&peptide_count, "P50", "sample-1", 2.0);

    let pibaq = run_canonical_collapse_quantification(QuantMethod::Pibaq, 3)?;
    assert_numeric_cell_close(&pibaq, "P50", "sample-1", 85.0);
    Ok(())
}

#[test]
fn features2proteins_ratio_matches_synthetic_oracle() -> Result<(), Box<dyn Error>> {
    let table = run_ratio_quantification()?;

    assert_eq!(
        table.headers,
        vec!["ProteinName".to_owned(), "plexA_2".to_owned()]
    );
    assert_numeric_cell_close(&table, "P1", "plexA_2", 1.5);
    Ok(())
}

#[test]
fn features2proteins_ratio_sdrf_pooled_multiplex_matches_python_oracle()
-> Result<(), Box<dyn Error>> {
    // SDRF-driven ratio quantification across two plexes (p1, p2). The reference
    // channel in each plex is marked by `characteristics[pooled sample] = pooled`
    // and the plex is derived from the `source name` prefix (`p1_1` -> `p1`).
    // Reference samples are excluded. Frozen values from the former Python
    // pipeline (tolerance 1e-9):
    //   ProteinName  p1_2  p1_3  p2_2  p2_3
    //            P1   1.5   0.5   1.0   0.5
    let table = run_ratio_multiplex_quantification()?;

    assert_eq!(
        table.headers,
        vec![
            "ProteinName".to_owned(),
            "p1_2".to_owned(),
            "p1_3".to_owned(),
            "p2_2".to_owned(),
            "p2_3".to_owned(),
        ]
    );
    assert_numeric_cell_close(&table, "P1", "p1_2", 1.5);
    assert_numeric_cell_close(&table, "P1", "p1_3", 0.5);
    assert_numeric_cell_close(&table, "P1", "p2_2", 1.0);
    assert_numeric_cell_close(&table, "P1", "p2_3", 0.5);
    Ok(())
}

// Non-vacuity guard for the per-plex reference grouping. The pipeline groups the
// reference intensity by plex (`source name` prefix: p1_1 -> p1), so each plex's
// samples are normalised against THAT plex's pooled channel. This test pins the
// per-plex oracle and proves it is genuinely different from a GLOBAL-reference
// computation that pools p1_1 and p2_1 together (a single `plex1`). Both
// frozen references use the former Python pipeline on the same fixture
// with different `sample_to_plex` maps:
//   per-plex {p1_*:p1, p2_*:p2}  -> P1: p1_2=1.5      p1_3=0.5      p2_2=1.0      p2_3=0.5
//   global   {all -> plex1}      -> P1: p1_2=-1.273447 p1_3=-2.273447 p2_2=1.887517 p2_3=1.387517
// If the per-plex grouping regressed to a single global reference, the per-plex
// asserts above (and the per-cell deltas below) would fail, so the parity test is
// not vacuously satisfied by any global-reference implementation.
#[test]
fn features2proteins_ratio_per_plex_differs_from_global_reference() -> Result<(), Box<dyn Error>> {
    let table = run_ratio_multiplex_quantification()?;

    // Per-plex oracle (the value the pipeline must produce), cell-exact.
    let per_plex = [
        ("p1_2", 1.5_f64),
        ("p1_3", 0.5_f64),
        ("p2_2", 1.0_f64),
        ("p2_3", 0.5_f64),
    ];
    // Global-reference oracle on the same fixture (single pooled reference).
    let global = [
        ("p1_2", -1.273_447_010_476_287_3_f64),
        ("p1_3", -2.273_447_010_476_287_f64),
        ("p2_2", 1.887_516_834_894_859_4_f64),
        ("p2_3", 1.387_516_834_894_859_4_f64),
    ];

    for ((sample, expected_per_plex), (_, global_value)) in per_plex.iter().zip(global.iter()) {
        assert_numeric_cell_close(&table, "P1", sample, *expected_per_plex);
        let delta = (expected_per_plex - global_value).abs();
        assert!(
            delta > 1e-3,
            "per-plex and global-reference oracles must differ at {sample}: per_plex={expected_per_plex}, global={global_value}, delta={delta}"
        );
    }
    Ok(())
}

/// `--min-unique` counts, per (protein, sample), the peptides with a ratio;
/// charge states of one peptide count once.
#[test]
fn features2proteins_ratio_min_unique_counts_peptides_with_a_ratio() -> Result<(), Box<dyn Error>> {
    let (_tempdir, root) = temp_root()?;
    create_dir_all(&root)?;
    let parquet = root.join("ratio_min_unique.features.parquet");
    let sdrf = root.join("ratio_min_unique.sdrf.tsv");
    let output = root.join("ratio_min_unique.protein.csv");

    // P1 has three peptides, but only PEPTIDEAK has a p1_2 ratio: MISSCASEPK
    // has no p1_2 intensity and MISSREFPK no reference intensity.
    let mut rows = Vec::new();
    for charge in [2, 3] {
        for (run, intensity) in [
            ("p1_ref.raw", 800.0),
            ("p1_a.raw", 1600.0),
            ("p1_b.raw", 1600.0),
        ] {
            rows.push(QpxRow::new_with_charge(
                "PEPTIDEAK",
                run,
                intensity,
                charge,
                &["P1"],
            ));
        }
    }
    for (sequence, run, intensity) in [
        ("MISSCASEPK", "p1_ref.raw", 800.0),
        ("MISSCASEPK", "p1_b.raw", 3200.0),
        ("MISSREFPK", "p1_a.raw", 800.0),
        ("MISSREFPK", "p1_b.raw", 800.0),
    ] {
        rows.push(QpxRow::new(sequence, run, intensity, &["P1"]));
    }
    for sequence in ["PEPTIDECK", "PEPTIDEDK"] {
        for (run, intensity) in [
            ("p1_ref.raw", 400.0),
            ("p1_a.raw", 800.0),
            ("p1_b.raw", 800.0),
        ] {
            rows.push(QpxRow::new(sequence, run, intensity, &["P2"]));
        }
    }
    write_qpx_rows(&parquet, &rows)?;
    write_ratio_multiplex_sdrf(&sdrf)?;

    let mut config = default_sum_config(parquet, sdrf, output.clone());
    config.quantification = QuantMethod::Ratio;
    config.filtering.min_unique_peptides = 2;
    run_features_to_proteins(&config)?;

    let table = read_csv(&output)?;
    assert_numeric_cell_close(&table, "P1", "p1_3", 1.5);
    assert_numeric_cell_close(&table, "P2", "p1_2", 1.0);
    let p1_2 = table
        .headers
        .iter()
        .position(|header| header == "p1_2")
        .ok_or("missing p1_2")?;
    assert!(
        table
            .rows
            .iter()
            .all(|row| row[0] != "P1" || row[p1_2].is_empty()),
        "P1 has one peptide with a p1_2 ratio: {table:?}"
    );
    Ok(())
}

#[test]
fn features2proteins_pibaq_allocates_family_shared_peptides() -> Result<(), Box<dyn Error>> {
    let table = run_family_pibaq_quantification()?;

    assert_numeric_cell_close(&table, "P5A", "sample-1", 250.0);
    assert_numeric_cell_close(&table, "P5B", "sample-1", 250.0 / 3.0);
    Ok(())
}

#[test]
fn features2proteins_pibaq_default_uses_unique_peptides_and_family_rows()
-> Result<(), Box<dyn Error>> {
    // P5A/P5B share two peptides; each member keeps only its own unique peptide.
    let table = run_family_pibaq_quantification_with(PibaqConfig::default())?;
    assert_numeric_cell_close(&table, "P5A", "sample-1", 300.0);
    assert_numeric_cell_close(&table, "P5B", "sample-1", 100.0);

    // P4A/P4B have no unique peptide: one family row instead of invented member values.
    let synthetic =
        run_synthetic_quantification_with(QuantMethod::Pibaq, 3, PibaqConfig::default())?;
    assert_numeric_cell_close(&synthetic, "P4A;P4B", "sample-1", 15.0);
    assert!(!synthetic.rows.iter().any(|row| {
        row.first()
            .is_some_and(|name| name == "P4A" || name == "P4B")
    }));
    assert_numeric_cell_close(&synthetic, "P1", "sample-1", 3450.0);
    Ok(())
}

#[test]
fn features2proteins_pibaq_stable_ratio_matches_legacy_on_one_anchored_sample()
-> Result<(), Box<dyn Error>> {
    let table = run_family_pibaq_quantification_with(PibaqConfig {
        shared_mode: PibaqSharedMode::StableRatio,
        ..PibaqConfig::default()
    })?;
    assert_numeric_cell_close(&table, "P5A", "sample-1", 250.0);
    assert_numeric_cell_close(&table, "P5B", "sample-1", 250.0 / 3.0);
    Ok(())
}

#[test]
fn features2proteins_lfq_methods_match_synthetic_oracles() -> Result<(), Box<dyn Error>> {
    // DirectLFQ oracle from the Mann-Labs `directlfq` package on the same 2-ion
    // x 2-sample P6 matrix: sample normalization removes the global 2x factor
    // between the samples, so both report the same intensity (total preserved at
    // 1000 = 500 + 500). The previous 200/400 oracle reflected the old native
    // approximation, not the real algorithm.
    let directlfq = run_lfq_quantification(QuantMethod::DirectLfq)?;
    assert_numeric_cell_close(&directlfq, "P6", "sample-1", 500.0);
    assert_numeric_cell_close(&directlfq, "P6", "sample-2", 500.0);

    // Cox Eq. 3 preserves the shared 2x peptide ratio. With external
    // normalization disabled, total input intensity is 1500 => [500, 1000].
    let maxlfq = run_lfq_quantification(QuantMethod::MaxLfq)?;
    assert_numeric_cell_close(&maxlfq, "P6", "sample-1", 500.0);
    assert_numeric_cell_close(&maxlfq, "P6", "sample-2", 1000.0);

    // The legacy flag is a no-op: neither path delegates to DirectLFQ.
    let maxlfq_builtin = run_lfq_quantification_builtin_maxlfq()?;
    assert_numeric_cell_close(&maxlfq_builtin, "P6", "sample-1", 500.0);
    assert_numeric_cell_close(&maxlfq_builtin, "P6", "sample-2", 1000.0);
    Ok(())
}

#[test]
fn features2proteins_maxlfq_preserves_species_after_contextual_maxima() -> Result<(), Box<dyn Error>>
{
    // Keep contextual maxima, then sum repeated observations of each species:
    // sample-1 has intensities [120, 40, 30], sample-2 is exactly 2x.
    // Cox's profile-total rescaling therefore gives [190, 380].
    let (_tempdir, root) = temp_root()?;
    create_dir_all(&root)?;
    let parquet = root.join("maxlfq_dup.features.parquet");
    let sdrf = root.join("maxlfq_dup.sdrf.tsv");
    let default_output = root.join("maxlfq_dup.default.csv");

    write_qpx_rows(
        &parquet,
        &[
            QpxRow::new_with_charge("PEPTIDEK", "run1.raw", 100.0, 2, &["P6"]),
            QpxRow::new_with_charge("PEPTIDEK", "run1.raw", 80.0, 2, &["P6"]),
            QpxRow::new_with_charge("PEPTIDEK", "run1.raw", 40.0, 3, &["P6"])
                .with_peptidoform("PEP[UNIMOD:35]TIDEK"),
            QpxRow::new("ANOTHERK", "run1.raw", 30.0, &["P6"]),
            QpxRow::new_with_charge("PEPTIDEK", "run2.raw", 20.0, 2, &["P6"]),
            QpxRow::new_with_charge("PEPTIDEK", "run3.raw", 200.0, 2, &["P6"]),
            QpxRow::new_with_charge("PEPTIDEK", "run3.raw", 160.0, 2, &["P6"]),
            QpxRow::new_with_charge("PEPTIDEK", "run3.raw", 80.0, 3, &["P6"])
                .with_peptidoform("PEP[UNIMOD:35]TIDEK"),
            QpxRow::new("ANOTHERK", "run3.raw", 60.0, &["P6"]),
            QpxRow::new_with_charge("PEPTIDEK", "run4.raw", 40.0, 2, &["P6"]),
        ],
    )?;
    std::fs::write(
        &sdrf,
        concat!(
            "source name\tassay name\tcomment[data file]\tcomment[label]\tcharacteristics[biological replicate]\tfactor value[cell line]\n",
            "sample-1\trun 1\trun1.raw\tAC=MS:1002038;NT=label free sample\t1\tA\n",
            "sample-1\trun 2\trun2.raw\tAC=MS:1002038;NT=label free sample\t2\tA\n",
            "sample-2\trun 3\trun3.raw\tAC=MS:1002038;NT=label free sample\t1\tB\n",
            "sample-2\trun 4\trun4.raw\tAC=MS:1002038;NT=label free sample\t2\tB\n",
        ),
    )?;

    let mut config = default_sum_config(parquet, sdrf, default_output.clone());
    config.quantification = QuantMethod::MaxLfq;
    run_features_to_proteins(&config)?;
    let default = read_csv(&default_output)?;
    assert_numeric_cell_close(&default, "P6", "sample-1", 190.0);
    assert_numeric_cell_close(&default, "P6", "sample-2", 380.0);
    Ok(())
}

#[test]
fn features2proteins_maxlfq_keeps_charge_specific_ratios() -> Result<(), Box<dyn Error>> {
    let (_tempdir, root) = temp_root()?;
    create_dir_all(&root)?;
    let parquet = root.join("species.features.parquet");
    let sdrf = root.join("species.sdrf.tsv");
    let output = root.join("species.proteins.csv");
    write_qpx_rows(
        &parquet,
        &[
            QpxRow::new_with_charge("PEPTIDEAK", "run1.raw", 1.0, 2, &["P6"]),
            QpxRow::new_with_charge("PEPTIDEAK", "run1.raw", 1.0, 3, &["P6"]),
            QpxRow::new("ANOTHERAK", "run1.raw", 1.0, &["P6"]),
            QpxRow::new_with_charge("PEPTIDEAK", "run2.raw", 1.0, 2, &["P6"]),
            QpxRow::new_with_charge("PEPTIDEAK", "run2.raw", 9.0, 3, &["P6"]),
            QpxRow::new("ANOTHERAK", "run2.raw", 3.0, &["P6"]),
        ],
    )?;
    write_synthetic_sdrf(&sdrf)?;
    let mut config = default_sum_config(parquet, sdrf, output.clone());
    config.quantification = QuantMethod::MaxLfq;
    run_features_to_proteins(&config)?;
    let table = read_csv(&output)?;
    // Three species ratios (1, 9, 3) imply 3-fold change with total 16.
    assert_numeric_cell_close(&table, "P6", "sample-1", 4.0);
    assert_numeric_cell_close(&table, "P6", "sample-2", 12.0);
    Ok(())
}

#[test]
fn features2proteins_maxlfq_stabilization_is_opt_in() -> Result<(), Box<dyn Error>> {
    let (_tempdir, root) = temp_root()?;
    create_dir_all(&root)?;
    let parquet = root.join("stabilization.features.parquet");
    let sdrf = root.join("stabilization.sdrf.tsv");
    let output = root.join("stabilization.proteins.csv");
    let sequences = (0..20)
        .map(|i| format!("{}K", "A".repeat(i + 7)))
        .collect::<Vec<_>>();
    let mut rows = Vec::new();
    for (i, sequence) in sequences.iter().enumerate() {
        rows.push(QpxRow::new(sequence, "run1.raw", 10.0, &["P6"]));
        if i < 2 {
            rows.push(QpxRow::new(sequence, "run2.raw", 1.0, &["P6"]));
        }
    }
    write_qpx_rows(&parquet, &rows)?;
    write_synthetic_sdrf(&sdrf)?;
    let mut config = default_sum_config(parquet, sdrf, output.clone());
    config.quantification = QuantMethod::MaxLfq;
    for (enabled, first, second) in [(false, 2020.0 / 11.0, 202.0 / 11.0), (true, 200.0, 2.0)] {
        config.maxlfq.stabilize = enabled;
        run_features_to_proteins(&config)?;
        let table = read_csv(&output)?;
        assert_numeric_cell_close(&table, "P6", "sample-1", first);
        assert_numeric_cell_close(&table, "P6", "sample-2", second);
    }
    Ok(())
}

#[test]
fn features2proteins_maxlfq_is_invariant_to_feature_order() -> Result<(), Box<dyn Error>> {
    let (_tempdir, root) = temp_root()?;
    create_dir_all(&root)?;
    let forward_parquet = root.join("maxlfq_order.forward.features.parquet");
    let reversed_parquet = root.join("maxlfq_order.reversed.features.parquet");
    let sdrf = root.join("maxlfq_order.sdrf.tsv");
    let forward_output = root.join("maxlfq_order.forward.csv");
    let reversed_output = root.join("maxlfq_order.reversed.csv");

    // Minimal observations from PXD002099 that exposed encounter-order IDs in
    // the delegated DirectLFQ solver. The two parquets carry identical data in
    // opposite row order.
    let rows = vec![
        QpxRow::new("LRTDETLR", "run1.raw", 1_661_357.0, &["A5Z2X5"]),
        QpxRow::new("LRTDETLR", "run2.raw", 2_011_746.0, &["A5Z2X5"]),
        QpxRow::new("LRTDETLR", "run3.raw", 771_094.9, &["A5Z2X5"]),
        QpxRow::new("LTGNPELSSLDEVLAK", "run1.raw", 3_310_899.0, &["A5Z2X5"]),
        QpxRow::new("LTGNPELSSLDEVLAK", "run2.raw", 2_914_053.0, &["A5Z2X5"]),
        QpxRow::new("LTGNPELSSLDEVLAK", "run3.raw", 4_332_763.0, &["A5Z2X5"]),
        QpxRow::new("LTGNPELSSLDEVLAK", "run4.raw", 5_018_000.0, &["A5Z2X5"]),
        QpxRow::new("LTGNPELSSLDEVLAK", "run5.raw", 4_421_422.0, &["A5Z2X5"]),
    ];
    write_qpx_rows(&forward_parquet, &rows)?;
    let mut reversed_rows = rows;
    reversed_rows.reverse();
    write_qpx_rows(&reversed_parquet, &reversed_rows)?;
    write_maxlfq_order_sdrf(&sdrf)?;

    let mut config = default_sum_config(forward_parquet, sdrf.clone(), forward_output.clone());
    config.quantification = QuantMethod::MaxLfq;
    run_features_to_proteins(&config)?;
    config.input.parquet = Some(reversed_parquet);
    config.output.protein_matrix = reversed_output.clone();
    run_features_to_proteins(&config)?;

    let forward = read_csv(&forward_output)?;
    let reversed = read_csv(&reversed_output)?;
    let protein_row = forward
        .rows
        .iter()
        .find(|row| row.first().is_some_and(|protein| protein == "A5Z2X5"))
        .expect("forward MaxLFQ protein row is missing");
    for sample in ["Sample 1", "Sample 2", "Sample 3"] {
        let column = forward
            .headers
            .iter()
            .position(|header| header == sample)
            .expect("forward MaxLFQ sample column is missing");
        let expected = protein_row[column].parse::<f64>()?;
        assert_numeric_cell_close(&reversed, "A5Z2X5", sample, expected);
    }
    Ok(())
}

/// One 4-channel plex. P1 has two concordant PSMs (channels 3 and 4 twice
/// channels 1 and 2) and one PSM a thousand times brighter with the opposite
/// profile; P2 has a single PSM.
fn write_vref_median_plex(root: &Path) -> Result<(PathBuf, PathBuf), Box<dyn Error>> {
    let parquet = root.join("vref.features.parquet");
    let sdrf = root.join("vref.sdrf.tsv");
    let channels = |values: [f32; 4]| -> Vec<(&'static str, f32)> {
        VREF_LABELS.into_iter().zip(values).collect()
    };
    let concordant = channels([100.0, 100.0, 200.0, 200.0]);
    let faint = channels([10.0, 10.0, 20.0, 20.0]);
    let bright = channels([100_000.0, 100_000.0, 50_000.0, 50_000.0]);
    let single = channels([50.0, 100.0, 200.0, 400.0]);
    let rows = [
        TmtRow {
            sequence: "PEPTIDEAK",
            run_file_name: "plex1",
            channels: &concordant,
            accessions: &["P1"],
        },
        TmtRow {
            sequence: "APEPTIDECK",
            run_file_name: "plex1",
            channels: &faint,
            accessions: &["P1"],
        },
        TmtRow {
            sequence: "ASHAEDPEPK",
            run_file_name: "plex1",
            channels: &bright,
            accessions: &["P1"],
        },
        TmtRow {
            sequence: "THIDPEAK",
            run_file_name: "plex1",
            channels: &single,
            accessions: &["P2"],
        },
    ];
    write_qpx_tmt_rows(&parquet, &rows)?;
    write_vref_sdrf(&sdrf)?;
    Ok((parquet, sdrf))
}

/// Samples S1 to S4 on the four channels of `plex1`, groups A, A, B, B.
fn write_vref_sdrf(sdrf: &Path) -> Result<(), Box<dyn Error>> {
    let mut text = String::from(
        "source name\tassay name\tcomment[data file]\tcomment[label]\tcomment[technical replicate]\tfactor value[group]\n",
    );
    for (index, label) in VREF_LABELS.iter().enumerate() {
        let group = if index < 2 { "A" } else { "B" };
        text.push_str(&format!(
            "S{}\trun 1 {label}\tplex1\t{label}\t1\t{group}\n",
            index + 1
        ));
    }
    std::fs::write(sdrf, text)?;
    Ok(())
}

const VREF_LABELS: [&str; 4] = ["TMT126", "TMT127N", "TMT127C", "TMT128N"];

/// A peptide whose row observes one channel yields no ratio, so it does not
/// count towards `--min-unique`.
#[test]
fn features2proteins_vref_median_counts_only_centred_peptides() -> Result<(), Box<dyn Error>> {
    let (_tempdir, root) = temp_root()?;
    create_dir_all(&root)?;
    let parquet = root.join("vref_count.features.parquet");
    let sdrf = root.join("vref_count.sdrf.tsv");
    let output = root.join("vref_count.protein.csv");
    let all: Vec<(&str, f32)> = VREF_LABELS
        .into_iter()
        .zip([100.0, 100.0, 200.0, 200.0])
        .collect();
    let rows = [
        TmtRow {
            sequence: "PEPTIDEAK",
            run_file_name: "plex1",
            channels: &all,
            accessions: &["P1"],
        },
        TmtRow {
            sequence: "APEPTIDECK",
            run_file_name: "plex1",
            channels: &[("TMT126", 300.0)],
            accessions: &["P1"],
        },
        TmtRow {
            sequence: "THIDPEAK",
            run_file_name: "plex1",
            channels: &all,
            accessions: &["P2"],
        },
        TmtRow {
            sequence: "ATHIDPECK",
            run_file_name: "plex1",
            channels: &all,
            accessions: &["P2"],
        },
    ];
    write_qpx_tmt_rows(&parquet, &rows)?;
    write_vref_sdrf(&sdrf)?;
    let mut config = default_sum_config(parquet, sdrf, output.clone());
    config.quantification = QuantMethod::VrefMedian;
    config.filtering.min_unique_peptides = 2;
    run_features_to_proteins(&config)?;
    let table = read_csv(&output)?;
    assert_numeric_cell_close(&table, "P2", "S1", 100.0);
    let s1 = table
        .headers
        .iter()
        .position(|header| header == "S1")
        .ok_or("missing S1")?;
    assert!(
        table
            .rows
            .iter()
            .all(|row| row[0] != "P1" || row[s1].is_empty()),
        "P1 has one centred peptide in S1: {table:?}"
    );
    Ok(())
}

/// Two proteins change in opposite directions; three of the five PSMs of each
/// carry a flat co-isolated signal, which their precursor purity shows. The
/// median follows the two pure PSMs, the methods that sum intensities do not
/// read the purity.
#[test]
fn features2proteins_vref_median_weighs_psms_by_their_purity() -> Result<(), Box<dyn Error>> {
    let (_tempdir, root) = temp_root()?;
    create_dir_all(&root)?;
    let sdrf = root.join("weighted.sdrf.tsv");
    write_vref_sdrf(&sdrf)?;
    let up = [100.0, 100.0, 400.0, 400.0];
    let down = [400.0, 400.0, 100.0, 100.0];
    let psms = [
        ("PEPTIDEAK", 1.0_f32),
        ("APEPTIDECK", 1.0),
        ("ASHAEDPEPK", 0.4),
        ("THIDPEAK", 0.4),
        ("SLNGPEAK", 0.4),
    ];
    let channels = [up, down]
        .iter()
        .flat_map(|profile| {
            psms.map(|(_, purity)| {
                VREF_LABELS
                    .into_iter()
                    .zip(profile.map(|own| purity * own + (1.0 - purity) * 250.0))
                    .collect::<Vec<_>>()
            })
        })
        .collect::<Vec<_>>();
    let rows = channels
        .iter()
        .enumerate()
        .map(|(index, channels)| {
            let (sequence, purity) = psms[index % psms.len()];
            let row = TmtRow {
                sequence,
                run_file_name: "plex1",
                channels,
                accessions: if index < psms.len() { &["P1"] } else { &["P2"] },
            };
            (row, f64::from(purity))
        })
        .collect::<Vec<_>>();
    let measured = root.join("measured.features.parquet");
    let plain = root.join("plain.features.parquet");
    write_andes_tmt_rows(&measured, &rows)?;
    write_qpx_tmt_rows(
        &plain,
        &rows.iter().map(|(row, _)| *row).collect::<Vec<_>>(),
    )?;
    let quantify = |parquet: &Path, method| -> Result<CsvTable, Box<dyn Error>> {
        let output = root.join("weighted.protein.csv");
        let mut config = default_sum_config(parquet.to_path_buf(), sdrf.clone(), output.clone());
        config.quantification = method;
        config.filtering.min_unique_peptides = 0;
        run_features_to_proteins(&config)?;
        read_csv(&output)
    };

    let weighted = quantify(&measured, QuantMethod::VrefMedian)?;
    for (protein, profile) in [("P1", up), ("P2", down)] {
        for (sample, expected) in ["S1", "S2", "S3", "S4"].into_iter().zip(profile) {
            assert_numeric_cell_close(&weighted, protein, sample, f64::from(expected));
        }
    }
    let unweighted = quantify(&plain, QuantMethod::VrefMedian)?;
    assert_numeric_cell_close(&unweighted, "P1", "S1", 190.0);
    for method in [QuantMethod::Sum, QuantMethod::TopN, QuantMethod::MaxLfq] {
        let (table, expected) = (quantify(&measured, method)?, quantify(&plain, method)?);
        assert_eq!(table.rows, expected.rows, "{method:?}");
    }
    Ok(())
}

/// Label-free rows list one intensity per run; vref-median needs the reporter
/// channels of one PSM.
#[test]
fn features2proteins_vref_median_rejects_rows_across_runs() -> Result<(), Box<dyn Error>> {
    let (_tempdir, root) = temp_root()?;
    create_dir_all(&root)?;
    let parquet = root.join("vref_lfq.features.parquet");
    let sdrf = root.join("vref_lfq.sdrf.tsv");
    let output = root.join("vref_lfq.protein.csv");
    let runs: [(&str, f32); 2] = [("run1", 100.0), ("run2", 200.0)];
    let rows = [
        TmtRow {
            sequence: "PEPTIDEAK",
            run_file_name: "run1",
            channels: &runs,
            accessions: &["P1"],
        },
        TmtRow {
            sequence: "APEPTIDECK",
            run_file_name: "run1",
            channels: &runs,
            accessions: &["P1"],
        },
    ];
    write_qpx_tmt_rows(&parquet, &rows)?;
    std::fs::write(
        &sdrf,
        concat!(
            "source name\tassay name\tcomment[data file]\tcomment[label]\tfactor value[group]\n",
            "S1\trun 1\trun1\tAC=MS:1002038;NT=label free sample\tA\n",
            "S2\trun 2\trun2\tAC=MS:1002038;NT=label free sample\tB\n",
        ),
    )?;
    let mut config = default_sum_config(parquet, sdrf, output.clone());
    config.filtering.min_unique_peptides = 1;
    run_features_to_proteins(&config)?;
    assert_numeric_cell_close(&read_csv(&output)?, "P1", "S2", 400.0);
    config.quantification = QuantMethod::VrefMedian;
    let error = run_features_to_proteins(&config)
        .err()
        .ok_or("rows across runs must be rejected")?;
    assert!(error.to_string().contains("several runs"), "{error}");
    Ok(())
}

#[test]
fn features2proteins_vref_median_resists_one_bright_psm() -> Result<(), Box<dyn Error>> {
    let (_tempdir, root) = temp_root()?;
    create_dir_all(&root)?;
    let (parquet, sdrf) = write_vref_median_plex(&root)?;
    let output = root.join("vref.protein.csv");
    let mut config = default_sum_config(parquet, sdrf, output.clone());
    config.filtering.min_unique_peptides = 1;
    run_features_to_proteins(&config)?;
    let summed = read_csv(&output)?;
    // The bright PSM decides the sum: channel 1 comes out above channel 3.
    assert_numeric_cell_close(&summed, "P1", "S1", 100_110.0);
    assert_numeric_cell_close(&summed, "P1", "S3", 50_220.0);

    config.quantification = QuantMethod::VrefMedian;
    run_features_to_proteins(&config)?;
    let table = read_csv(&output)?;
    // Each PSM is centred on its own mean log2 intensity; the median of the
    // centred values follows the two concordant PSMs. The protein's median row
    // mean (that of the concordant PSM) restores the intensity scale.
    for (sample, expected) in [("S1", 100.0), ("S2", 100.0), ("S3", 200.0), ("S4", 200.0)] {
        assert_numeric_cell_close(&table, "P1", sample, expected);
    }
    // A single-PSM protein reproduces that PSM's reporter intensities.
    for (sample, expected) in [("S1", 50.0), ("S2", 100.0), ("S3", 200.0), ("S4", 400.0)] {
        assert_numeric_cell_close(&table, "P2", sample, expected);
    }
    Ok(())
}

#[test]
fn features2proteins_vref_median_rejects_peptide_cell_normalization() -> Result<(), Box<dyn Error>>
{
    let (_tempdir, root) = temp_root()?;
    create_dir_all(&root)?;
    let (parquet, sdrf) = write_vref_median_plex(&root)?;
    let mut config = default_sum_config(parquet, sdrf, root.join("vref.protein.csv"));
    config.quantification = QuantMethod::VrefMedian;
    config.normalization.sample_method = "hierarchical".to_owned();
    assert!(run_features_to_proteins(&config).is_err());
    Ok(())
}

#[test]
fn features2proteins_protein_median_center_equalizes_sample_medians() -> Result<(), Box<dyn Error>>
{
    let (_tempdir, root) = temp_root()?;
    create_dir_all(&root)?;
    let (parquet, sdrf) = write_vref_median_plex(&root)?;
    let output = root.join("vref.protein.csv");
    let mut config = default_sum_config(parquet, sdrf, output.clone());
    config.filtering.min_unique_peptides = 1;
    config.quantification = QuantMethod::VrefMedian;
    config.normalization.protein_median_center = true;
    run_features_to_proteins(&config)?;
    let table = read_csv(&output)?;
    // Before centring the sample medians (log2, over P1 and P2) differ:
    // S1 = log2(sqrt(100 * 50)), S4 = log2(sqrt(200 * 400)). Afterwards every
    // sample has the same median and keeps its within-sample protein ratios.
    let value = |protein: &str, sample: &str| -> Result<f64, Box<dyn Error>> {
        let column = table
            .headers
            .iter()
            .position(|header| header == sample)
            .ok_or("missing sample column")?;
        let row = table
            .rows
            .iter()
            .find(|row| row[0] == protein)
            .ok_or("missing protein row")?;
        Ok(row[column].parse::<f64>()?)
    };
    let mut medians = Vec::new();
    for sample in ["S1", "S2", "S3", "S4"] {
        let p1 = value("P1", sample)?;
        let p2 = value("P2", sample)?;
        medians.push((p1.log2() + p2.log2()) / 2.0);
    }
    for median in &medians[1..] {
        assert!((median - medians[0]).abs() < 1e-9, "{medians:?}");
    }
    // Within-sample protein ratios are unchanged: P1 / P2 in S1 stays 100 / 50.
    assert!((value("P1", "S1")? / value("P2", "S1")? - 2.0).abs() < 1e-9);
    assert!((value("P1", "S4")? / value("P2", "S4")? - 0.5).abs() < 1e-9);
    Ok(())
}

#[test]
fn features2proteins_ratio_writes_ratios_at_or_below_the_reference() -> Result<(), Box<dyn Error>> {
    let (_tempdir, root) = temp_root()?;
    create_dir_all(&root)?;
    let parquet = root.join("ratio_low.features.parquet");
    let sdrf = root.join("ratio_low.sdrf.tsv");
    let output = root.join("ratio_low.protein.csv");
    write_qpx_rows(
        &parquet,
        &[
            QpxRow::new("PEPTIDEAK", "ref.raw", 200.0, &["P1"]),
            QpxRow::new("PEPTIDEAK", "case.raw", 100.0, &["P1"]),
            QpxRow::new("APEPTIDECK", "ref.raw", 400.0, &["P1"]),
            QpxRow::new("APEPTIDECK", "case.raw", 200.0, &["P1"]),
            QpxRow::new("THIDPEAK", "ref.raw", 300.0, &["P2"]),
            QpxRow::new("THIDPEAK", "case.raw", 300.0, &["P2"]),
            QpxRow::new("ATHIDPECK", "ref.raw", 300.0, &["P2"]),
            QpxRow::new("ATHIDPECK", "case.raw", 300.0, &["P2"]),
        ],
    )?;
    write_ratio_sdrf(&sdrf)?;
    let mut config = default_sum_config(parquet, sdrf, output.clone());
    config.quantification = QuantMethod::Ratio;
    config.irs.reference_samples = Some(vec!["plexA_1".to_owned()]);
    run_features_to_proteins(&config)?;
    let table = read_csv(&output)?;
    // Ratio values are log2: a case at half the reference is -1, an equal one 0.
    assert_numeric_cell_close(&table, "P1", "plexA_2", -1.0);
    assert_numeric_cell_close(&table, "P2", "plexA_2", 0.0);
    // A ratio equal to the reference is observed by the coverage filter.
    config.coverage_threshold = Some(1.0);
    run_features_to_proteins(&config)?;
    assert_numeric_cell_close(&read_csv(&output)?, "P2", "plexA_2", 0.0);
    Ok(())
}
