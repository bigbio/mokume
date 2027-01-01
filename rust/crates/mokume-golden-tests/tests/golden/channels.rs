use mokume_core::TmtRowMerge;

use super::*;

static PLEX: [&str; 4] = ["TMT126", "TMT127N", "TMT127C", "TMT128N"];

static PSMS: [(&str, &str, [f32; 4]); 5] = [
    ("P1", "PEPTIDEAK", [90_000.0, 100.0, 200.0, 300.0]),
    ("P1", "PEPTIDEAK", [5.0, 500.0, 900.0, 1_700.0]),
    ("P1", "APEPTIDECK", [70.0, 10.0, 20.0, 40.0]),
    ("P2", "THIDPEAK", [8.0, 50.0, 100.0, 200.0]),
    ("P2", "ATHIDPECK", [3.0, 400.0, 300.0, 100.0]),
];

fn write_plex(parquet: &Path, channels: &[usize]) -> Result<(), Box<dyn Error>> {
    let values = PSMS.map(|(_, _, values)| {
        channels
            .iter()
            .map(|&channel| (PLEX[channel], values[channel]))
            .collect::<Vec<_>>()
    });
    let rows = PSMS
        .iter()
        .zip(&values)
        .map(|((protein, sequence, _), channels)| TmtRow {
            sequence,
            run_file_name: "plex1",
            channels,
            accessions: std::slice::from_ref(protein),
        })
        .collect::<Vec<_>>();
    write_qpx_tmt_rows(parquet, &rows)
}

fn write_sheet(sdrf: &Path, labels: &[&str]) -> Result<(), Box<dyn Error>> {
    let mut text = String::from(
        "source name\tassay name\tcomment[data file]\tcomment[label]\tcomment[technical replicate]\tfactor value[group]\n",
    );
    for label in labels {
        text.push_str(&format!(
            "S-{label}\trun 1 {label}\tplex1.raw\t{label}\t1\tA\n"
        ));
    }
    std::fs::write(sdrf, text)?;
    Ok(())
}

#[test]
fn features2proteins_skips_channels_that_the_sdrf_omits() -> Result<(), Box<dyn Error>> {
    let (_tempdir, root) = temp_root()?;
    create_dir_all(&root)?;
    let (full, listed) = (root.join("full.parquet"), root.join("listed.parquet"));
    write_plex(&full, &[0, 1, 2, 3])?;
    write_plex(&listed, &[1, 2, 3])?;
    let sdrf = root.join("listed.sdrf.tsv");
    write_sheet(&sdrf, &PLEX[1..])?;
    let quantify = |parquet: &Path, method, row_merge| -> Result<CsvTable, Box<dyn Error>> {
        let output = root.join("protein.csv");
        let mut config = default_sum_config(parquet.to_path_buf(), sdrf.clone(), output.clone());
        config.quantification = method;
        config.filtering.min_unique_peptides = 0;
        if method == QuantMethod::Sum {
            config.normalization.run_method = "median".to_owned();
            config.normalization.sample_method = "globalmedian".to_owned();
        }
        config.tmt.row_merge = row_merge;
        run_features_to_proteins(&config)?;
        read_csv(&output)
    };

    for (method, row_merge) in [
        (QuantMethod::VrefMedian, TmtRowMerge::default()),
        (QuantMethod::Sum, TmtRowMerge::default()),
        (QuantMethod::Sum, TmtRowMerge::BestRow),
    ] {
        let table = quantify(&full, method, row_merge)?;
        let expected = quantify(&listed, method, row_merge)?;
        assert_eq!(table.headers, expected.headers, "{method:?} {row_merge:?}");
        assert_eq!(table.rows, expected.rows, "{method:?} {row_merge:?}");
        assert_eq!(table.rows.len(), 2, "{method:?} {row_merge:?}");
    }
    Ok(())
}

#[test]
fn features2peptides_skips_channels_that_the_sdrf_omits() -> Result<(), Box<dyn Error>> {
    let (_tempdir, root) = temp_root()?;
    create_dir_all(&root)?;
    let (full, listed) = (root.join("full.parquet"), root.join("listed.parquet"));
    write_plex(&full, &[0, 1, 2, 3])?;
    write_plex(&listed, &[1, 2, 3])?;
    let sdrf = root.join("listed.sdrf.tsv");
    write_sheet(&sdrf, &PLEX[1..])?;
    let export = |parquet: &Path| -> Result<CsvTable, Box<dyn Error>> {
        let output = root.join("peptides.csv");
        let mut config = default_peptides_config(parquet.to_path_buf(), output.clone());
        config.input.sdrf = Some(sdrf.clone());
        config.filtering.min_unique_peptides = 0;
        run_features_to_peptides(&config)?;
        read_csv(&output)
    };
    let (table, expected) = (export(&full)?, export(&listed)?);
    assert_eq!(table.headers, expected.headers);
    assert_eq!(table.rows, expected.rows);
    assert!(!table.rows.is_empty());
    Ok(())
}

#[test]
fn a_sheet_channel_that_no_feature_has_is_still_rejected() -> Result<(), Box<dyn Error>> {
    let (_tempdir, root) = temp_root()?;
    create_dir_all(&root)?;
    let parquet = root.join("full.parquet");
    write_plex(&parquet, &[0, 1, 2, 3])?;
    let sdrf = root.join("renamed.sdrf.tsv");
    write_sheet(&sdrf, &["TMT126", "TMT127N", "TMT127C", "TMT128"])?;
    let mut config = default_sum_config(parquet, sdrf, root.join("protein.csv"));
    config.filtering.min_unique_peptides = 0;
    let error = run_features_to_proteins(&config)
        .err()
        .ok_or("TMT128N was taken as an unused channel")?
        .to_string();
    assert!(error.contains("label `TMT128N`"), "{error}");
    assert!(error.contains("no feature has `tmt128`"), "{error}");
    Ok(())
}

#[test]
fn an_irs_reference_that_the_sdrf_omits_is_still_rejected() -> Result<(), Box<dyn Error>> {
    let (_tempdir, root) = temp_root()?;
    create_dir_all(&root)?;
    let parquet = root.join("full.parquet");
    write_plex(&parquet, &[0, 1, 2, 3])?;
    let sdrf = root.join("listed.sdrf.tsv");
    write_sheet(&sdrf, &PLEX[1..])?;
    let mut config = default_peptides_config(parquet, root.join("peptides.csv"));
    config.input.sdrf = Some(sdrf);
    config.filtering.min_unique_peptides = 0;
    config.irs = Some(IrsChannelConfig {
        channel: "TMT126".to_owned(),
        stat: IrsStat::Median,
        scope: IrsScope::Global,
    });
    let error = run_features_to_peptides(&config)
        .err()
        .ok_or("the reference channel has no sample")?
        .to_string();
    assert!(error.contains("label `TMT126`"), "{error}");
    Ok(())
}

#[test]
fn an_omitted_channel_still_corrects_the_impurities_of_the_others() -> Result<(), Box<dyn Error>> {
    let (_tempdir, root) = temp_root()?;
    create_dir_all(&root)?;
    let parquet = root.join("full.parquet");
    write_plex(&parquet, &[0, 1, 2, 3])?;
    let impurities = root.join("impurities.tsv");
    std::fs::write(
        &impurities,
        "126\t0\t0\t5\t0\n127N\t0\t0\t4\t0\n127C\t0\t2\t3\t0\n128N\t0\t1\t0\t0\n",
    )?;
    let quantify = |labels: &[&str], correct: bool| -> Result<CsvTable, Box<dyn Error>> {
        let (sdrf, output) = (root.join("plex.sdrf.tsv"), root.join("protein.csv"));
        write_sheet(&sdrf, labels)?;
        let mut config = default_sum_config(parquet.clone(), sdrf, output.clone());
        config.filtering.min_unique_peptides = 0;
        config.tmt.impurity_table = correct.then(|| impurities.clone());
        run_features_to_proteins(&config)?;
        read_csv(&output)
    };
    let values = |table: &CsvTable| -> Vec<Vec<String>> {
        PLEX[1..]
            .iter()
            .filter_map(|label| {
                let sample = format!("S-{label}");
                let column = table.headers.iter().position(|header| *header == sample)?;
                Some(table.rows.iter().map(|row| row[column].clone()).collect())
            })
            .collect()
    };
    let every_channel = values(&quantify(&PLEX, true)?);
    let listed = values(&quantify(&PLEX[1..], true)?);
    assert_eq!(every_channel.len(), 3);
    assert_eq!(listed, every_channel);
    assert_ne!(listed, values(&quantify(&PLEX[1..], false)?));
    Ok(())
}

/// An MSstats table of the plex; `name` writes a channel from its position.
fn write_msstats(
    path: &Path,
    channels: &[usize],
    name: fn(usize) -> String,
) -> Result<(), Box<dyn Error>> {
    let mut text =
        String::from("ProteinName,PeptideSequence,PrecursorCharge,Run,Channel,Intensity\n");
    for (protein, sequence, values) in &PSMS {
        for &channel in channels {
            let (channel, value) = (name(channel), values[channel]);
            text.push_str(&format!(
                "{protein},{sequence},2,plex1.raw,{channel},{value}\n"
            ));
        }
    }
    std::fs::write(path, text)?;
    Ok(())
}

fn quantify_msstats(
    root: &Path,
    table: &Path,
    labels: &[&str],
) -> Result<CsvTable, Box<dyn Error>> {
    let (sdrf, output) = (root.join("plex.sdrf.tsv"), root.join("protein.csv"));
    write_sheet(&sdrf, labels)?;
    let mut config = default_sum_config(table.to_path_buf(), sdrf, output.clone());
    config.input.msstats = config.input.parquet.take();
    config.filtering.min_unique_peptides = 0;
    config.normalization.sample_method = "globalmedian".to_owned();
    run_features_to_proteins(&config)?;
    read_csv(&output)
}

#[test]
fn msstats_channels_that_the_sdrf_omits_are_skipped() -> Result<(), Box<dyn Error>> {
    let (_tempdir, root) = temp_root()?;
    create_dir_all(&root)?;
    let (full, listed) = (root.join("full.csv"), root.join("listed.csv"));
    let names: [fn(usize) -> String; 2] = [
        |channel| PLEX[channel].to_owned(),
        |channel| (channel + 1).to_string(),
    ];
    for name in names {
        write_msstats(&full, &[0, 1, 2, 3], name)?;
        write_msstats(&listed, &[1, 2, 3], name)?;
        let table = quantify_msstats(&root, &full, &PLEX[1..])?;
        let expected = quantify_msstats(&root, &listed, &PLEX[1..])?;
        assert_eq!(table.headers, expected.headers);
        assert_eq!(table.rows, expected.rows);
        assert_eq!(table.rows.len(), 2);
    }
    Ok(())
}

#[test]
fn an_msstats_channel_under_another_name_is_still_rejected() -> Result<(), Box<dyn Error>> {
    let (_tempdir, root) = temp_root()?;
    create_dir_all(&root)?;
    let table = root.join("full.csv");
    for (name, sheet, expected) in [
        (
            (|channel| PLEX[channel].to_owned()) as fn(usize) -> String,
            ["TMT126", "TMT127N", "TMT127C", "TMT128C"],
            "no feature has `tmt128c`",
        ),
        (
            |channel| (channel + 1).to_string(),
            ["TMT127N", "TMT127C", "TMT128N", "TMT128C"],
            "no feature has `tmt128c`",
        ),
        (
            |channel| format!("channel {channel}"),
            PLEX,
            "MSstats channel `channel 0` is not declared by the SDRF plex",
        ),
    ] {
        write_msstats(&table, &[0, 1, 2, 3], name)?;
        let error = quantify_msstats(&root, &table, &sheet)
            .err()
            .ok_or("the channels do not match")?
            .to_string();
        assert!(error.contains(expected), "{error}");
    }
    Ok(())
}
