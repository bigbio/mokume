use super::*;

#[test]
fn features2proteins_sum_matches_synthetic_golden_matrix() -> Result<(), Box<dyn Error>> {
    let table = run_synthetic_quantification(QuantMethod::Sum, 3)?;
    assert_sum_table(&table)
}

#[test]
fn features2proteins_preserves_biological_replicate_peptide_rows() -> Result<(), Box<dyn Error>> {
    let (_tempdir, root) = temp_root()?;
    create_dir_all(&root)?;
    let parquet = root.join("bioreplicate.features.parquet");
    let sdrf = root.join("bioreplicate.sdrf.tsv");

    write_qpx_rows(
        &parquet,
        &[
            QpxRow::new("PEPTIDEAK", "run1.raw", 100.0, &["P1"]),
            QpxRow::new("APEPTIDECK", "run1.raw", 200.0, &["P1"]),
            QpxRow::new("PEPTIDEAK", "run2.raw", 300.0, &["P1"]),
            QpxRow::new("APEPTIDECK", "run2.raw", 400.0, &["P1"]),
        ],
    )?;
    std::fs::write(
        &sdrf,
        concat!(
            "source name\tassay name\tcomment[data file]\tcomment[label]\tcharacteristics[biological replicate]\tfactor value[cell line]\n",
            "sample-1\trun 1\trun1.raw\tAC=MS:1002038;NT=label free sample\t1\tA\n",
            "sample-1\trun 2\trun2.raw\tAC=MS:1002038;NT=label free sample\t2\tA\n",
        ),
    )?;

    for (method, expected) in [
        (QuantMethod::Sum, 1000.0),
        (QuantMethod::Median, 250.0),
        (QuantMethod::TopN, 300.0),
        (QuantMethod::PeptideCount, 4.0),
    ] {
        let output = root.join(format!("{}.csv", method.as_str()));
        let mut config = default_sum_config(parquet.clone(), sdrf.clone(), output.clone());
        config.quantification = method;
        config.topn_peptides = 3;
        run_features_to_proteins(&config)?;
        let table = read_csv(&output)?;
        let actual = table
            .rows
            .first()
            .and_then(|row| row.get(1))
            .expect("missing protein matrix value")
            .parse::<f64>()?;
        assert!(
            (actual - expected).abs() <= 1e-12,
            "{} collapsed biological-replicate peptide rows: {actual} != {expected}",
            method.as_str()
        );
    }
    Ok(())
}

#[test]
fn features2proteins_exports_python_compatible_peptide_intermediates() -> Result<(), Box<dyn Error>>
{
    let (_tempdir, root) = temp_root()?;
    create_dir_all(&root)?;
    let parquet = root.join("export.features.parquet");
    let sdrf = root.join("export.sdrf.tsv");
    let output = root.join("export.protein.csv");
    let peptides = root.join("export.peptides.csv");

    write_qpx_rows(
        &parquet,
        &[
            QpxRow::new("PEPTIDEAK", "run1.raw", 100.0, &["P1"]),
            QpxRow::new("PEPTIDEAK", "run1.raw", 150.0, &["P1"]),
            QpxRow::new("APEPTIDECK", "run1.raw", 200.0, &["P1"]),
            QpxRow::new("PEPTIDEAK", "run2.raw", 300.0, &["P1"]),
            QpxRow::new("APEPTIDECK", "run2.raw", 400.0, &["P1"]),
            QpxRow::new("ONEPEPTK", "run1.raw", 999.0, &["P2"]),
        ],
    )?;
    write_synthetic_sdrf(&sdrf)?;

    let mut config = default_sum_config(parquet, sdrf, output);
    config.output.export_peptides = Some(peptides.clone());
    run_features_to_proteins(&config)?;

    let table = read_csv(&peptides)?;
    assert_eq!(
        table.headers,
        vec![
            "ProteinName".to_owned(),
            "PeptideCanonical".to_owned(),
            "SampleID".to_owned(),
            "BioReplicate".to_owned(),
            "Condition".to_owned(),
            "NormIntensity".to_owned(),
        ]
    );
    assert_eq!(
        table.rows,
        vec![
            vec![
                "P1".to_owned(),
                "APEPTIDECK".to_owned(),
                "sample-1".to_owned(),
                "1".to_owned(),
                "A".to_owned(),
                "200".to_owned(),
            ],
            vec![
                "P1".to_owned(),
                "APEPTIDECK".to_owned(),
                "sample-2".to_owned(),
                "1".to_owned(),
                "B".to_owned(),
                "400".to_owned(),
            ],
            vec![
                "P1".to_owned(),
                "PEPTIDEAK".to_owned(),
                "sample-1".to_owned(),
                "1".to_owned(),
                "A".to_owned(),
                "150".to_owned(),
            ],
            vec![
                "P1".to_owned(),
                "PEPTIDEAK".to_owned(),
                "sample-2".to_owned(),
                "1".to_owned(),
                "B".to_owned(),
                "300".to_owned(),
            ],
        ]
    );
    Ok(())
}

// `--export-peptides` applies dataset-level sample normalization before
// export. Here the samples have matching peptide ranks, so quantile
// normalization equalizes their values.
#[test]
fn features2proteins_export_peptides_applies_dataset_normalization() -> Result<(), Box<dyn Error>> {
    let (_tempdir, root) = temp_root()?;
    create_dir_all(&root)?;
    let parquet = root.join("qn.features.parquet");
    let sdrf = root.join("qn.sdrf.tsv");
    let output = root.join("qn.protein.csv");
    let peptides = root.join("qn.peptides.csv");

    // sample-1: APEPTIDECK=200 > PEPTIDEAK=150; sample-2: APEPTIDECK=400 >
    // PEPTIDEAK=300. Ranks agree across samples, so quantile normalization gives
    // each peptide the same value in both samples, distinct from the raw sums.
    write_qpx_rows(
        &parquet,
        &[
            QpxRow::new("PEPTIDEAK", "run1.raw", 150.0, &["P1"]),
            QpxRow::new("APEPTIDECK", "run1.raw", 200.0, &["P1"]),
            QpxRow::new("PEPTIDEAK", "run2.raw", 300.0, &["P1"]),
            QpxRow::new("APEPTIDECK", "run2.raw", 400.0, &["P1"]),
        ],
    )?;
    write_synthetic_sdrf(&sdrf)?;

    let mut config = default_sum_config(parquet, sdrf, output);
    config.normalization.sample_method = "quantile".to_owned();
    config.output.export_peptides = Some(peptides.clone());
    run_features_to_proteins(&config)?;

    let table = read_csv(&peptides)?;
    // The normalized export omits BioReplicate and Condition.
    assert_eq!(
        table.headers,
        vec![
            "ProteinName",
            "PeptideCanonical",
            "SampleID",
            "NormIntensity"
        ],
        "dataset-level normalization export must drop BioReplicate/Condition"
    );
    let value = |protein: &str, canonical: &str, sample: &str| -> Result<f64, Box<dyn Error>> {
        let row = table
            .rows
            .iter()
            .find(|row| {
                row.first().map(String::as_str) == Some(protein)
                    && row.get(1).map(String::as_str) == Some(canonical)
                    && row.get(2).map(String::as_str) == Some(sample)
            })
            .ok_or_else(|| -> Box<dyn Error> {
                format!("missing row ({protein}, {canonical}, {sample})").into()
            })?;
        let raw = row
            .get(3)
            .ok_or_else(|| -> Box<dyn Error> { "missing NormIntensity column".into() })?;
        raw.parse::<f64>()
            .map_err(|_| -> Box<dyn Error> { format!("'{raw}' is not numeric").into() })
    };

    let apc_s1 = value("P1", "APEPTIDECK", "sample-1")?;
    let apc_s2 = value("P1", "APEPTIDECK", "sample-2")?;
    let pep_s1 = value("P1", "PEPTIDEAK", "sample-1")?;
    let pep_s2 = value("P1", "PEPTIDEAK", "sample-2")?;

    // Quantile equalizes the two samples (ranks agree).
    assert!(
        (apc_s1 - apc_s2).abs() <= 1e-6,
        "APEPTIDECK not equalized: {apc_s1} vs {apc_s2}"
    );
    assert!(
        (pep_s1 - pep_s2).abs() <= 1e-6,
        "PEPTIDEAK not equalized: {pep_s1} vs {pep_s2}"
    );
    // Rank preserved, and the values differ from the raw sums (200 / 150),
    // proving the dataset-level normalization reached the export.
    assert!(apc_s1 > pep_s1, "rank not preserved: {apc_s1} !> {pep_s1}");
    assert!(
        (apc_s1 - 200.0).abs() > 1e-6,
        "export looks un-normalized (still the raw sum 200): {apc_s1}"
    );
    Ok(())
}

// `--shared-peptides razor` counts a shared feature row (`unique = false`) for
// the protein group in that row. SHAREDPEPK sits on A's row, so it adds to A's
// sum and not to B's; the shared row that lists A and B forms the group A;B.
// The default drops both rows.
#[test]
fn features2proteins_shared_peptides_razor_counts_rows_for_their_own_group()
-> Result<(), Box<dyn Error>> {
    let (_tempdir, root) = temp_root()?;
    create_dir_all(&root)?;
    let parquet = root.join("razor.features.parquet");
    let sdrf = root.join("razor.sdrf.tsv");
    write_qpx_rows(
        &parquet,
        &[
            QpxRow::new("PEPTIDEAK", "run1.raw", 100.0, &["A"]),
            QpxRow::new("PEPTIDEAK", "run2.raw", 300.0, &["A"]),
            QpxRow::new("QASTVWK", "run1.raw", 200.0, &["B"]),
            QpxRow::new("QASTVWK", "run2.raw", 400.0, &["B"]),
            QpxRow::new_shared("SHAREDPEPK", "run1.raw", 50.0, &["A"]),
            QpxRow::new_shared("SHAREDPEPK", "run2.raw", 60.0, &["A"]),
            QpxRow::new_shared("GHILMVK", "run1.raw", 70.0, &["A", "B"]),
        ],
    )?;
    write_synthetic_sdrf(&sdrf)?;
    let run = |mode: SharedPeptides| -> Result<CsvTable, Box<dyn Error>> {
        let output = root.join(format!("razor.{mode:?}.csv"));
        let mut config = default_sum_config(parquet.clone(), sdrf.clone(), output.clone());
        config.filtering.min_unique_peptides = 0;
        config.shared_peptides = mode;
        run_features_to_proteins(&config)?;
        read_csv(&output)
    };

    let dropped = run(SharedPeptides::Drop)?;
    assert_numeric_cell_close(&dropped, "A", "sample-1", 100.0);
    assert_numeric_cell_close(&dropped, "A", "sample-2", 300.0);
    assert_numeric_cell_close(&dropped, "B", "sample-1", 200.0);
    assert!(
        dropped
            .rows
            .iter()
            .all(|row| row.first().is_none_or(|protein| protein != "A;B")),
        "drop must not quantify the shared-only group"
    );

    let razor = run(SharedPeptides::Razor)?;
    assert_numeric_cell_close(&razor, "A", "sample-1", 150.0);
    assert_numeric_cell_close(&razor, "A", "sample-2", 360.0);
    assert_numeric_cell_close(&razor, "B", "sample-1", 200.0);
    assert_numeric_cell_close(&razor, "B", "sample-2", 400.0);
    assert_numeric_cell_close(&razor, "A;B", "sample-1", 70.0);

    // The median pre-pass counts the kept shared rows: sample-1 has the
    // median of 100, 200, 50 and 70 (85), sample-2 that of 300, 400 and 60.
    let output = root.join("razor.global-median.csv");
    let mut config = default_sum_config(parquet.clone(), sdrf.clone(), output.clone());
    config.filtering.min_unique_peptides = 0;
    config.shared_peptides = SharedPeptides::Razor;
    config.normalization.sample_method = "global_median".to_owned();
    run_features_to_proteins(&config)?;
    let normalized = read_csv(&output)?;
    let global = f64::midpoint(85.0, 300.0);
    assert_numeric_cell_close(&normalized, "A", "sample-1", 150.0 * global / 85.0);
    assert_numeric_cell_close(&normalized, "A", "sample-2", 360.0 * global / 300.0);
    Ok(())
}

// Ratio names a row by its whole group, as the other methods do: the unique
// row of A;B counts for A;B, not for A, and under razor so does its shared row.
#[test]
fn ratio_shared_peptides_razor_counts_rows_for_their_own_group() -> Result<(), Box<dyn Error>> {
    let (_tempdir, root) = temp_root()?;
    create_dir_all(&root)?;
    let parquet = root.join("ratio_razor.features.parquet");
    let sdrf = root.join("ratio_razor.sdrf.tsv");
    write_qpx_rows(
        &parquet,
        &[
            QpxRow::new("PEPTIDEAK", "ref.raw", 100.0, &["A"]),
            QpxRow::new("PEPTIDEAK", "case.raw", 200.0, &["A"]),
            QpxRow::new_shared("GHILMVK", "ref.raw", 100.0, &["A", "B"]),
            QpxRow::new_shared("GHILMVK", "case.raw", 800.0, &["A", "B"]),
            QpxRow::new("LMNPEPK", "ref.raw", 100.0, &["A", "B"]),
            QpxRow::new("LMNPEPK", "case.raw", 1600.0, &["A", "B"]),
        ],
    )?;
    write_ratio_sdrf(&sdrf)?;
    // A;B: log2 16, and with razor the median of log2 8 and log2 16.
    for (shared, expected) in [(SharedPeptides::Drop, 4.0), (SharedPeptides::Razor, 3.5)] {
        let output = root.join(format!("ratio_razor.{shared:?}.csv"));
        let mut config = default_sum_config(parquet.clone(), sdrf.clone(), output.clone());
        config.quantification = QuantMethod::Ratio;
        config.irs.reference_samples = Some(vec!["plexA_1".to_owned()]);
        config.filtering.min_unique_peptides = 0;
        config.shared_peptides = shared;
        run_features_to_proteins(&config)?;
        let table = read_csv(&output)?;
        assert_numeric_cell_close(&table, "A", "plexA_2", 1.0);
        assert_numeric_cell_close(&table, "A;B", "plexA_2", expected);
    }
    Ok(())
}

// QPX 1.4 marks every MaxQuant peptide of the group A;B shared. The pepmap
// maps PEPTIDEAK to the group only, so it counts as unique to A;B, and
// GHILMVK also to C, so it stays shared and `razor` counts it for A;B too.
// Both count for the group, under its name.
#[test]
fn ratio_counts_group_specific_and_razor_peptides_for_one_group() -> Result<(), Box<dyn Error>> {
    let (_tempdir, root) = temp_root()?;
    create_dir_all(&root)?;
    let parquet = root.join("ds.feature.parquet");
    let sdrf = root.join("ds.sdrf.tsv");
    write_qpx_rows_with_footer(
        &parquet,
        &[
            QpxRow::new_shared("PEPTIDEAK", "ref.raw", 100.0, &["A", "B"]),
            QpxRow::new_shared("PEPTIDEAK", "case.raw", 200.0, &["A", "B"]),
            QpxRow::new_shared("GHILMVK", "ref.raw", 100.0, &["A", "B"]),
            QpxRow::new_shared("GHILMVK", "case.raw", 800.0, &["A", "B"]),
            QpxRow::new("CPEPTIDEK", "ref.raw", 100.0, &["C"]),
            QpxRow::new("CPEPTIDEK", "case.raw", 100.0, &["C"]),
        ],
        &[
            ("qpx_version", "1.4"),
            ("writer_version", "1.4.0"),
            ("creator", "maxquant"),
        ],
    )?;
    write_qpx_pepmap(
        &root.join("ds.pepmap.parquet"),
        &[
            ("PEPTIDEAK", &["A", "B"]),
            ("GHILMVK", &["A", "B", "C"]),
            ("CPEPTIDEK", &["C"]),
        ],
    )?;
    write_ratio_sdrf(&sdrf)?;
    // log2 2 from PEPTIDEAK; with razor, the median of log2 2 and log2 8.
    for (shared, expected) in [(SharedPeptides::Drop, 1.0), (SharedPeptides::Razor, 2.0)] {
        let output = root.join(format!("ds.{shared:?}.csv"));
        let mut config = default_sum_config(parquet.clone(), sdrf.clone(), output.clone());
        config.quantification = QuantMethod::Ratio;
        config.irs.reference_samples = Some(vec!["plexA_1".to_owned()]);
        config.filtering.min_unique_peptides = 0;
        config.shared_peptides = shared;
        run_features_to_proteins(&config)?;
        let table = read_csv(&output)?;
        let proteins = table
            .rows
            .iter()
            .filter_map(|row| row.first().map(String::as_str))
            .collect::<HashSet<_>>();
        assert_eq!(proteins, HashSet::from(["A;B", "C"]), "{shared:?}");
        assert_numeric_cell_close(&table, "A;B", "plexA_2", expected);
    }
    Ok(())
}
