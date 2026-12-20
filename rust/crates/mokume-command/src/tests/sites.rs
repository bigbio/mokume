use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow::array::{
    ArrayRef, BooleanArray, Float64Array, Int32Array, Int64Array, ListArray, StringArray,
    StructArray,
};
use arrow::buffer::OffsetBuffer;
use arrow::datatypes::{DataType, Field, Fields};
use arrow::record_batch::RecordBatch;
use clap::Parser;
use mokume_pipeline::{DEFAULT_MAX_LOCAL_FLR, DEFAULT_MIN_SITE_PROBABILITY, FeatureToSitesConfig};
use parquet::arrow::ArrowWriter;
use tempfile::TempDir;

use crate::{Cli, Commands, Features2SitesArgs, QuantifyCommands, run_from_args};

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

const BASE: [&str; 12] = [
    "mokume",
    "quantify",
    "features2sites",
    "-p",
    "features.parquet",
    "--localization",
    "plex1.psm.parquet",
    "-s",
    "samples.sdrf.tsv",
    "--fasta",
    "proteins.fasta",
    "-o",
];

fn argv(extra: &[&str]) -> Vec<String> {
    BASE.iter()
        .copied()
        .chain(["sites.tsv"])
        .chain(extra.iter().copied())
        .map(ToOwned::to_owned)
        .collect()
}

fn sites_args(argv: &[String]) -> TestResult<Features2SitesArgs> {
    match Cli::try_parse_from(argv)?.command {
        Commands::Quantify(args) => match args.command {
            QuantifyCommands::Features2Sites(args) => Ok(*args),
            _ => Err("expected features2sites".into()),
        },
        _ => Err("expected quantify".into()),
    }
}

fn config(extra: &[&str]) -> TestResult<FeatureToSitesConfig> {
    Ok(sites_args(&argv(extra))?.into_config()?)
}

#[test]
fn features2sites_help_lists_options() -> TestResult {
    let mut command = <Cli as clap::CommandFactory>::command();
    command.build();
    let quantify = command
        .find_subcommand_mut("quantify")
        .ok_or("no quantify")?;
    let sites = quantify
        .find_subcommand_mut("features2sites")
        .ok_or("no features2sites")?;
    let help = sites.render_long_help().to_string();
    for option in [
        "--parquet",
        "--localization",
        "--sdrf",
        "--fasta",
        "--modification",
        "--max-local-flr",
        "--min-site-probability",
        "--irs-reference-sample",
        "--irs-plex-column",
        "--ratio-normalization",
        "--output",
    ] {
        assert!(help.contains(option), "missing `{option}` in help:\n{help}");
    }
    Ok(())
}

#[test]
fn features2sites_requires_modification() {
    let argv = argv(&[]);
    let error = Cli::try_parse_from(&argv).expect_err("no --modification");
    assert!(
        error.to_string().contains("--modification"),
        "unexpected error: {error}"
    );
    let with = argv
        .iter()
        .map(String::as_str)
        .chain(["--modification", "UNIMOD:21"]);
    assert!(Cli::try_parse_from(with).is_ok());
}

#[test]
fn features2sites_defaults() -> TestResult {
    let config = config(&["--modification", "UNIMOD:21"])?;
    assert_eq!(config.max_local_flr, DEFAULT_MAX_LOCAL_FLR);
    assert_eq!(config.min_site_probability, DEFAULT_MIN_SITE_PROBABILITY);
    assert_eq!(config.modifications, ["UNIMOD:21"]);
    assert_eq!(config.ratio.normalization, "median");
    assert!(!config.irs.enabled);
    Ok(())
}

#[test]
fn features2sites_ratio_normalization_can_be_none() -> TestResult {
    let config = config(&[
        "--modification",
        "UNIMOD:21",
        "--ratio-normalization",
        "NONE",
    ])?;
    assert_eq!(config.ratio.normalization, "none");
    Ok(())
}

#[test]
fn features2sites_passes_reference_and_plex_options() -> TestResult {
    let config = config(&[
        "--modification",
        "UNIMOD:21",
        "--modification",
        "UNIMOD:1",
        "--max-local-flr",
        "0.05",
        "--min-site-probability",
        "0.9",
        "--irs-reference-sample",
        "ref1",
        "--irs-plex-column",
        "comment[plex]",
        "--irs-missing-reference",
        "drop",
        "--ratio-fraction-merge",
        "max",
    ])?;
    assert_eq!(config.modifications, ["UNIMOD:21", "UNIMOD:1"]);
    assert_eq!(config.max_local_flr, 0.05);
    assert_eq!(config.min_site_probability, 0.9);
    assert_eq!(config.irs.reference_samples, Some(vec!["ref1".to_owned()]));
    assert_eq!(config.irs.plex_column.as_deref(), Some("comment[plex]"));
    assert_eq!(config.ratio.fraction_merge, "max");
    Ok(())
}

#[test]
fn features2sites_rejects_irs_missing_reference_other_than_drop() {
    let args = argv(&[
        "--modification",
        "UNIMOD:21",
        "--irs-missing-reference",
        "keep",
    ]);
    let error = sites_args(&args)
        .and_then(|args| Ok(args.into_config()?))
        .expect_err("keep is not a ratio option");
    assert!(error.to_string().contains("drop"), "{error}");
}

#[test]
fn features2sites_localization_directory_takes_sorted_psm_parquets() -> TestResult {
    let directory = TempDir::new()?;
    for name in ["b.psm.parquet", "a.psm.parquet", "notes.txt", "c.parquet"] {
        File::create(directory.path().join(name))?;
    }
    let dir = directory.path().to_string_lossy().into_owned();
    let mut args = argv(&["--modification", "UNIMOD:21"]);
    args[6] = dir;
    let config = sites_args(&args)?.into_config()?;
    let names = config
        .localization
        .iter()
        .map(|path| {
            path.file_name()
                .map(|name| name.to_string_lossy().into_owned())
        })
        .collect::<Vec<_>>();
    assert_eq!(
        names,
        [
            Some("a.psm.parquet".to_owned()),
            Some("b.psm.parquet".to_owned())
        ]
    );
    Ok(())
}

#[test]
fn features2sites_localization_paths_are_read_once() -> TestResult {
    let directory = TempDir::new()?;
    for name in ["a.psm.parquet", "b.psm.parquet"] {
        File::create(directory.path().join(name))?;
    }
    let dir = directory.path().to_string_lossy().into_owned();
    let file = directory
        .path()
        .join("a.psm.parquet")
        .to_string_lossy()
        .into_owned();
    // The same file directly, through its directory, and through a second spelling of it.
    let mut args = argv(&[
        "--modification",
        "UNIMOD:21",
        "--localization",
        &dir,
        "--localization",
        &format!("{dir}/./a.psm.parquet"),
    ]);
    args[6] = file;
    let config = sites_args(&args)?.into_config()?;
    let names = config
        .localization
        .iter()
        .map(|path| {
            path.file_name()
                .map(|name| name.to_string_lossy().into_owned())
        })
        .collect::<Vec<_>>();
    assert_eq!(
        names,
        [
            Some("a.psm.parquet".to_owned()),
            Some("b.psm.parquet".to_owned())
        ]
    );
    Ok(())
}

#[test]
fn features2sites_missing_reference_help_has_no_keep_default() -> TestResult {
    let mut command = <Cli as clap::CommandFactory>::command();
    command.build();
    let sites = command
        .find_subcommand_mut("quantify")
        .and_then(|quantify| quantify.find_subcommand_mut("features2sites"))
        .ok_or("no features2sites")?;
    let help = sites
        .get_arguments()
        .find(|argument| argument.get_id() == "irs_missing_reference")
        .and_then(|argument| argument.get_help())
        .ok_or("no --irs-missing-reference help")?
        .to_string();
    assert!(!help.contains("[default: keep]"), "{help}");
    assert!(help.contains("features2sites"), "{help}");
    Ok(())
}

#[test]
fn features2sites_localization_files_are_repeatable() -> TestResult {
    let config = config(&[
        "--modification",
        "UNIMOD:21",
        "--localization",
        "plex2.psm.parquet",
    ])?;
    assert_eq!(
        config.localization,
        [
            PathBuf::from("plex1.psm.parquet"),
            PathBuf::from("plex2.psm.parquet")
        ]
    );
    Ok(())
}

#[test]
fn features2sites_empty_localization_directory_is_an_error() -> TestResult {
    let directory = TempDir::new()?;
    File::create(directory.path().join("other.parquet"))?;
    let mut args = argv(&["--modification", "UNIMOD:21"]);
    args[6] = directory.path().to_string_lossy().into_owned();
    let error = sites_args(&args)?.into_config().expect_err("no psm files");
    assert!(error.to_string().contains("psm.parquet"), "{error}");
    Ok(())
}

const PROTEIN: &str = "sp|P00001|TEST_HUMAN";
// 1-based: M1 K2 A3 A4 A5 S6 G7 E8 A9 A10 V11 K12
const PROTEIN_SEQUENCE: &str = "MKAAASGEAAVK";
const PEPTIDE: &str = "AAASGEAAVK";
const SDRF: &str = concat!(
    "source name\tcomment[data file]\tcomment[label]\n",
    "ref1\tplex1.raw\tTMT126\n",
    "S1\tplex1.raw\tTMT127N\n",
    "S2\tplex1.raw\tTMT127C\n",
);

/// Three precursors of one phospho site; S1 is 2, 4 and 16 times the reference
/// (log2 1, 2, 4) and S2 equals it.
const CHANNELS: [[f64; 3]; 3] = [
    [100.0, 200.0, 100.0],
    [100.0, 400.0, 100.0],
    [100.0, 1600.0, 100.0],
];

fn feature_intensities() -> TestResult<ListArray> {
    let channel_fields = Fields::from(vec![
        Field::new("label", DataType::Utf8, false),
        Field::new("intensity", DataType::Float64, false),
    ]);
    let n = CHANNELS.len();
    let channels = StructArray::try_new(
        channel_fields.clone(),
        vec![
            Arc::new(StringArray::from(
                (0..n)
                    .flat_map(|_| ["TMT126", "TMT127N", "TMT127C"])
                    .collect::<Vec<_>>(),
            )) as ArrayRef,
            Arc::new(Float64Array::from(
                CHANNELS.iter().flatten().copied().collect::<Vec<_>>(),
            )) as ArrayRef,
        ],
        None,
    )?;
    let intensities = ListArray::try_new(
        Arc::new(Field::new(
            "element",
            DataType::Struct(channel_fields),
            true,
        )),
        OffsetBuffer::from_lengths((0..n).map(|_| 3)),
        Arc::new(channels),
        None,
    )?;
    Ok(intensities)
}

fn write_features(path: &Path) -> TestResult {
    let n = CHANNELS.len();
    let intensities = feature_intensities()?;
    let proteins = ListArray::try_new(
        Arc::new(Field::new("element", DataType::Utf8, true)),
        OffsetBuffer::from_lengths((0..n).map(|_| 1)),
        Arc::new(StringArray::from(vec![PROTEIN; n])),
        None,
    )?;
    let batch = RecordBatch::try_from_iter([
        (
            "feature_id",
            Arc::new(Int64Array::from(vec![1, 2, 3])) as ArrayRef,
        ),
        (
            "sequence",
            Arc::new(StringArray::from(vec![PEPTIDE; n])) as ArrayRef,
        ),
        (
            "peptidoform",
            Arc::new(StringArray::from(vec!["AAAS(Phospho)GEAAVK"; n])) as ArrayRef,
        ),
        (
            "charge",
            Arc::new(Int32Array::from(vec![2, 3, 4])) as ArrayRef,
        ),
        (
            "run_file_name",
            Arc::new(StringArray::from(vec!["plex1"; n])) as ArrayRef,
        ),
        (
            "is_decoy",
            Arc::new(BooleanArray::from(vec![false; n])) as ArrayRef,
        ),
        (
            "unique",
            Arc::new(BooleanArray::from(vec![true; n])) as ArrayRef,
        ),
        ("intensities", Arc::new(intensities) as ArrayRef),
        ("pg_accessions", Arc::new(proteins) as ArrayRef),
    ])?;
    write_batch(path, &batch)
}

fn candidate_fields() -> Fields {
    Fields::from(vec![
        Field::new("position", DataType::Int32, false),
        Field::new("amino_acid", DataType::Utf8, true),
        Field::new("accession", DataType::Utf8, true),
        Field::new("assigned", DataType::Boolean, false),
    ])
}

/// A localization file in the onsite shape: S4 of the peptide is phosphorylated.
fn write_psms(path: &Path) -> TestResult {
    let n = CHANNELS.len();
    let candidates = StructArray::try_new(
        candidate_fields(),
        vec![
            Arc::new(Int32Array::from(vec![4; n])) as ArrayRef,
            Arc::new(StringArray::from(vec!["S"; n])) as ArrayRef,
            Arc::new(StringArray::from(vec!["UNIMOD:21"; n])) as ArrayRef,
            Arc::new(BooleanArray::from(vec![true; n])) as ArrayRef,
        ],
        None,
    )?;
    let candidates = ListArray::try_new(
        Arc::new(Field::new(
            "element",
            DataType::Struct(candidate_fields()),
            true,
        )),
        OffsetBuffer::from_lengths((0..n).map(|_| 1)),
        Arc::new(candidates),
        None,
    )?;
    let batch = RecordBatch::try_from_iter([
        (
            "feature_id",
            Arc::new(Int64Array::from(vec![1, 2, 3])) as ArrayRef,
        ),
        (
            "sequence",
            Arc::new(StringArray::from(vec![PEPTIDE; n])) as ArrayRef,
        ),
        (
            "is_decoy",
            Arc::new(BooleanArray::from(vec![false; n])) as ArrayRef,
        ),
        (
            "anchor_protein",
            Arc::new(StringArray::from(vec![PROTEIN; n])) as ArrayRef,
        ),
        ("modification_candidates", Arc::new(candidates) as ArrayRef),
    ])?;
    write_batch(path, &batch)
}

fn write_batch(path: &Path, batch: &RecordBatch) -> TestResult {
    let mut writer = ArrowWriter::try_new(File::create(path)?, batch.schema(), None)?;
    writer.write(batch)?;
    writer.close()?;
    Ok(())
}

/// Runs the command on the fixture and returns the output lines.
fn run_fixture(extra: &[&str]) -> TestResult<Vec<Vec<String>>> {
    let directory = TempDir::new()?;
    let root = directory.path();
    write_features(&root.join("features.parquet"))?;
    let runs = root.join("runs");
    std::fs::create_dir(&runs)?;
    write_psms(&runs.join("plex1.psm.parquet"))?;
    std::fs::write(root.join("samples.sdrf.tsv"), SDRF)?;
    std::fs::write(
        root.join("proteins.fasta"),
        format!(">{PROTEIN} test\n{PROTEIN_SEQUENCE}\n"),
    )?;
    let output = root.join("sites.tsv");
    let path = |name: &str| root.join(name).to_string_lossy().into_owned();
    let mut args = vec![
        "mokume".to_owned(),
        "quantify".to_owned(),
        "features2sites".to_owned(),
        "--parquet".to_owned(),
        path("features.parquet"),
        "--localization".to_owned(),
        runs.to_string_lossy().into_owned(),
        "--sdrf".to_owned(),
        path("samples.sdrf.tsv"),
        "--fasta".to_owned(),
        path("proteins.fasta"),
        "--modification".to_owned(),
        "UNIMOD:21".to_owned(),
        "--irs-reference-sample".to_owned(),
        "ref1".to_owned(),
        "-o".to_owned(),
        output.to_string_lossy().into_owned(),
    ];
    args.extend(extra.iter().map(|arg| (*arg).to_owned()));
    run_from_args(args)?;
    let text = std::fs::read_to_string(output)?;
    Ok(text
        .lines()
        .map(|line| line.split('\t').map(ToOwned::to_owned).collect())
        .collect())
}

#[test]
fn features2sites_writes_the_site_table() -> TestResult {
    let table = run_fixture(&["--ratio-normalization", "none"])?;
    assert_eq!(
        table[0],
        [
            "site_id",
            "protein",
            "residue",
            "position",
            "modification",
            "multiplicity",
            "sample",
            "log2_ratio",
            "n_features"
        ]
    );
    let row = table
        .iter()
        .find(|row| row[0] == "P00001_S6_UNIMOD:21_1" && row[6] == "S1")
        .ok_or("no S6 row for S1")?;
    assert_eq!(row[1..6], ["P00001", "S", "6", "UNIMOD:21", "1"]);
    assert!((row[7].parse::<f64>()? - 2.0).abs() < 1e-9, "{row:?}");
    assert_eq!(row[8], "3");
    Ok(())
}

#[test]
fn features2sites_centres_on_the_sample_median_by_default() -> TestResult {
    let table = run_fixture(&[])?;
    let row = table
        .iter()
        .find(|row| row[0] == "P00001_S6_UNIMOD:21_1" && row[6] == "S1")
        .ok_or("no S6 row for S1")?;
    assert!(row[7].parse::<f64>()?.abs() < 1e-9, "{row:?}");
    Ok(())
}
