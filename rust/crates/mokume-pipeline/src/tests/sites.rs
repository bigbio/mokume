use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow::array::{
    ArrayRef, BooleanArray, Float64Array, Int32Array, Int64Array, ListArray, StringArray,
    StructArray, UInt64Array,
};
use arrow::buffer::OffsetBuffer;
use arrow::datatypes::{DataType, Field, Fields};
use arrow::record_batch::RecordBatch;
use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use tempfile::TempDir;

use crate::sites::{FeatureToSitesConfig, SitesSummary, run_features_to_sites};
use mokume_core::{IrsConfig, RatioConfig};

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

const PHOSPHO: &str = "UNIMOD:21";
const PROTEIN: &str = "sp|P00001|TEST_HUMAN";
// 1-based: M1 K2 A3 A4 A5 S6 G7 E8 A9 A10 V11 K12 R13 T14 P15 S16 Y17 E18 K19 L20
const PROTEIN_SEQUENCE: &str = "MKAAASGEAAVKRTPSYEKL";
/// Peptide 3-12; its S4 is S6 of the protein.
const PEPTIDE_A: &str = "AAASGEAAVK";
/// Peptide 14-19; its T1 is T14 and its S3 is S16 of the protein.
const PEPTIDE_B: &str = "TPSYEK";

const SDRF: &str = concat!(
    "source name\tcharacteristics[pooled sample]\tcomment[data file]\tcomment[label]\n",
    "ref1\tpooled\tplex1.raw\tTMT126\n",
    "S1\tnot pooled\tplex1.raw\tTMT127N\n",
    "S2\tnot pooled\tplex1.raw\tTMT127C\n",
    "ref2\tpooled\tplex2.raw\tTMT126\n",
    "S3\tnot pooled\tplex2.raw\tTMT127N\n",
    "S4\tnot pooled\tplex2.raw\tTMT127C\n",
);

/// One QPX feature: reporter intensities of TMT126 (the reference), TMT127N
/// and TMT127C.
struct Feature {
    feature_id: i64,
    sequence: &'static str,
    peptidoform: &'static str,
    charge: i32,
    run: &'static str,
    channels: [f64; 3],
}

const fn feature(
    feature_id: i64,
    (sequence, peptidoform): (&'static str, &'static str),
    charge: i32,
    run: &'static str,
    channels: [f64; 3],
) -> Feature {
    Feature {
        feature_id,
        sequence,
        peptidoform,
        charge,
        run,
        channels,
    }
}

const A_PS: (&str, &str) = (PEPTIDE_A, "AAAS(Phospho)GEAAVK");
const B_PS: (&str, &str) = (PEPTIDE_B, "TPS(Phospho)YEK");
const B_PT: (&str, &str) = (PEPTIDE_B, "T(Phospho)PSYEK");
const B_PTPS: (&str, &str) = (PEPTIDE_B, "T(Phospho)PS(Phospho)YEK");

/// log2 ratios to the reference, per feature: S1 / S2 in plex1, S3 / S4 in plex2.
const FEATURES: [Feature; 8] = [
    // S6, multiplicity 1: S1 1, 2, 4; S2 0, 0, 0.
    feature(1, A_PS, 2, "plex1", [100.0, 200.0, 100.0]),
    feature(2, A_PS, 3, "plex1", [100.0, 400.0, 100.0]),
    feature(3, A_PS, 4, "plex1", [100.0, 1600.0, 100.0]),
    // S16, multiplicity 1: S1 1, S2 -1.
    feature(4, B_PS, 2, "plex1", [100.0, 200.0, 50.0]),
    // T14, multiplicity 1: S1 5, S2 0.
    feature(5, B_PT, 3, "plex1", [100.0, 3200.0, 100.0]),
    // T14 and S16, multiplicity 2: S1 3, S2 0.
    feature(6, B_PTPS, 2, "plex1", [100.0, 800.0, 100.0]),
    // S6, multiplicity 1: S3 3, S4 0.
    feature(7, A_PS, 2, "plex2", [100.0, 800.0, 100.0]),
    // Unmodified: no localization.
    feature(8, (PEPTIDE_A, PEPTIDE_A), 2, "plex2", [100.0, 100.0, 100.0]),
];

/// One localized PSM: (peptide position, residue) of each assigned phospho site.
struct Psm {
    feature_id: i64,
    sequence: &'static str,
    sites: &'static [(i32, &'static str)],
}

const PLEX1_PSMS: [Psm; 6] = [
    Psm {
        feature_id: 1,
        sequence: PEPTIDE_A,
        sites: &[(4, "S")],
    },
    Psm {
        feature_id: 2,
        sequence: PEPTIDE_A,
        sites: &[(4, "S")],
    },
    Psm {
        feature_id: 3,
        sequence: PEPTIDE_A,
        sites: &[(4, "S")],
    },
    Psm {
        feature_id: 4,
        sequence: PEPTIDE_B,
        sites: &[(3, "S")],
    },
    Psm {
        feature_id: 5,
        sequence: PEPTIDE_B,
        sites: &[(1, "T")],
    },
    Psm {
        feature_id: 6,
        sequence: PEPTIDE_B,
        sites: &[(1, "T"), (3, "S")],
    },
];

const PLEX2_PSMS: [Psm; 1] = [Psm {
    feature_id: 7,
    sequence: PEPTIDE_A,
    sites: &[(4, "S")],
}];

/// A run with localizations but no features in the parquet.
const PLEX3_PSMS: [Psm; 1] = [Psm {
    feature_id: 99,
    sequence: PEPTIDE_A,
    sites: &[(4, "S")],
}];

fn write_features(path: &Path, features: &[Feature]) -> TestResult {
    write_batch(path, &features_batch(features)?)
}

fn feature_list_columns(features: &[Feature]) -> TestResult<(ListArray, ListArray)> {
    let channel_fields = Fields::from(vec![
        Field::new("label", DataType::Utf8, false),
        Field::new("intensity", DataType::Float64, false),
    ]);
    let labels = features
        .iter()
        .flat_map(|_| ["TMT126", "TMT127N", "TMT127C"])
        .collect::<Vec<_>>();
    let values = features
        .iter()
        .flat_map(|feature| feature.channels)
        .collect::<Vec<_>>();
    let channels = StructArray::try_new(
        channel_fields.clone(),
        vec![
            Arc::new(StringArray::from(labels)) as ArrayRef,
            Arc::new(Float64Array::from(values)) as ArrayRef,
        ],
        None,
    )?;
    let intensities = ListArray::try_new(
        Arc::new(Field::new(
            "element",
            DataType::Struct(channel_fields),
            true,
        )),
        OffsetBuffer::from_lengths(features.iter().map(|_| 3)),
        Arc::new(channels),
        None,
    )?;
    let proteins = ListArray::try_new(
        Arc::new(Field::new("element", DataType::Utf8, true)),
        OffsetBuffer::from_lengths(features.iter().map(|_| 1)),
        Arc::new(StringArray::from(vec![PROTEIN; features.len()])),
        None,
    )?;
    Ok((intensities, proteins))
}

fn features_batch(features: &[Feature]) -> TestResult<RecordBatch> {
    let (intensities, proteins) = feature_list_columns(features)?;
    // QPX names the anchor protein by its accession.
    let anchors = StringArray::from(vec!["P00001"; features.len()]);
    let batch = RecordBatch::try_from_iter([
        (
            "feature_id",
            Arc::new(Int64Array::from(
                features.iter().map(|f| f.feature_id).collect::<Vec<_>>(),
            )) as ArrayRef,
        ),
        (
            "sequence",
            Arc::new(StringArray::from(
                features.iter().map(|f| f.sequence).collect::<Vec<_>>(),
            )) as ArrayRef,
        ),
        (
            "peptidoform",
            Arc::new(StringArray::from(
                features.iter().map(|f| f.peptidoform).collect::<Vec<_>>(),
            )) as ArrayRef,
        ),
        (
            "charge",
            Arc::new(Int32Array::from(
                features.iter().map(|f| f.charge).collect::<Vec<_>>(),
            )) as ArrayRef,
        ),
        (
            "run_file_name",
            Arc::new(StringArray::from(
                features.iter().map(|f| f.run).collect::<Vec<_>>(),
            )) as ArrayRef,
        ),
        (
            "is_decoy",
            Arc::new(BooleanArray::from(vec![false; features.len()])) as ArrayRef,
        ),
        (
            "unique",
            Arc::new(BooleanArray::from(vec![true; features.len()])) as ArrayRef,
        ),
        ("intensities", Arc::new(intensities) as ArrayRef),
        ("pg_accessions", Arc::new(proteins) as ArrayRef),
        ("anchor_protein", Arc::new(anchors) as ArrayRef),
    ])?;
    Ok(batch)
}

fn candidate_fields() -> Fields {
    Fields::from(vec![
        Field::new("position", DataType::Int32, false),
        Field::new("amino_acid", DataType::Utf8, true),
        Field::new("accession", DataType::Utf8, true),
        Field::new("assigned", DataType::Boolean, false),
    ])
}

fn psm_candidates(psms: &[Psm]) -> TestResult<ListArray> {
    let sites = psms
        .iter()
        .flat_map(|psm| psm.sites.iter())
        .collect::<Vec<_>>();
    let candidates = StructArray::try_new(
        candidate_fields(),
        vec![
            Arc::new(Int32Array::from(
                sites
                    .iter()
                    .map(|(position, _)| *position)
                    .collect::<Vec<_>>(),
            )) as ArrayRef,
            Arc::new(StringArray::from(
                sites
                    .iter()
                    .map(|(_, residue)| *residue)
                    .collect::<Vec<_>>(),
            )) as ArrayRef,
            Arc::new(StringArray::from(vec![PHOSPHO; sites.len()])) as ArrayRef,
            Arc::new(BooleanArray::from(vec![true; sites.len()])) as ArrayRef,
        ],
        None,
    )?;
    let candidates = ListArray::try_new(
        Arc::new(Field::new(
            "element",
            DataType::Struct(candidate_fields()),
            true,
        )),
        OffsetBuffer::from_lengths(psms.iter().map(|psm| psm.sites.len())),
        Arc::new(candidates),
        None,
    )?;
    Ok(candidates)
}

/// A localization file in the onsite shape, without an anchor protein (the QPX
/// PSM view has none): each peptide is placed on that of its feature. Every
/// site is the only placement of its modification, so no LucXor score is needed.
fn write_psms(path: &Path, psms: &[Psm]) -> TestResult {
    let candidates = psm_candidates(psms)?;
    let batch = RecordBatch::try_from_iter([
        (
            "feature_id",
            Arc::new(Int64Array::from(
                psms.iter().map(|psm| psm.feature_id).collect::<Vec<_>>(),
            )) as ArrayRef,
        ),
        (
            "sequence",
            Arc::new(StringArray::from(
                psms.iter().map(|psm| psm.sequence).collect::<Vec<_>>(),
            )) as ArrayRef,
        ),
        (
            "is_decoy",
            Arc::new(BooleanArray::from(vec![false; psms.len()])) as ArrayRef,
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

/// The two-plex fixture on disk: features, one localization file per run
/// (plex1, plex2 and plex3, which has no features), SDRF and FASTA.
struct Fixture {
    directory: TempDir,
    parquet: PathBuf,
    sdrf: PathBuf,
    fasta: PathBuf,
}

impl Fixture {
    fn new() -> TestResult<Self> {
        let directory = TempDir::new()?;
        let root = directory.path();
        let parquet = root.join("features.parquet");
        write_features(&parquet, &FEATURES)?;
        write_psms(&root.join("plex1.psm.parquet"), &PLEX1_PSMS)?;
        write_psms(&root.join("plex2.psm.parquet"), &PLEX2_PSMS)?;
        write_psms(&root.join("plex3.psm.parquet"), &PLEX3_PSMS)?;
        let sdrf = root.join("samples.sdrf.tsv");
        std::fs::write(&sdrf, SDRF)?;
        let fasta = root.join("proteins.fasta");
        std::fs::write(&fasta, format!(">{PROTEIN} test\n{PROTEIN_SEQUENCE}\n"))?;
        Ok(Self {
            directory,
            parquet,
            sdrf,
            fasta,
        })
    }

    fn localization(&self, runs: &[&str]) -> Vec<PathBuf> {
        runs.iter()
            .map(|run| self.directory.path().join(format!("{run}.psm.parquet")))
            .collect()
    }

    fn config(&self, runs: &[&str], normalization: &str, output: &str) -> FeatureToSitesConfig {
        FeatureToSitesConfig {
            parquet: self.parquet.clone(),
            localization: self.localization(runs),
            sdrf: self.sdrf.clone(),
            fasta: self.fasta.clone(),
            modifications: vec![PHOSPHO.to_owned()],
            max_local_flr: 0.01,
            min_site_probability: 0.75,
            ratio: RatioConfig {
                normalization: normalization.to_owned(),
                ..RatioConfig::default()
            },
            irs: IrsConfig::default(),
            output: self.directory.path().join(output),
        }
    }
}

/// One output row: (site_id, sample) -> the other columns as text.
type Table = Vec<Vec<String>>;

const HEADER: [&str; 9] = [
    "site_id",
    "protein",
    "residue",
    "position",
    "modification",
    "multiplicity",
    "sample",
    "log2_ratio",
    "n_features",
];

fn read_tsv(path: &Path) -> TestResult<Table> {
    let text = std::fs::read_to_string(path)?;
    let mut lines = text.lines();
    let header = lines.next().ok_or("empty output")?;
    assert_eq!(header.split('\t').collect::<Vec<_>>(), HEADER);
    Ok(lines
        .map(|line| line.split('\t').map(ToOwned::to_owned).collect())
        .collect())
}

fn run(config: &FeatureToSitesConfig) -> TestResult<(SitesSummary, Table)> {
    let summary = run_features_to_sites(config)?;
    let table = read_tsv(&config.output)?;
    Ok((summary, table))
}

/// The (log2_ratio, n_features) of a site in a sample.
fn cell(table: &Table, site_id: &str, sample: &str) -> TestResult<(f64, usize)> {
    let row = table
        .iter()
        .find(|row| row[0] == site_id && row[6] == sample)
        .ok_or_else(|| format!("no row for {site_id} in {sample}"))?;
    Ok((row[7].parse()?, row[8].parse()?))
}

fn assert_cell(table: &Table, site_id: &str, sample: &str, expected: (f64, usize)) -> TestResult {
    let (ratio, features) = cell(table, site_id, sample)?;
    assert!(
        (ratio - expected.0).abs() < 1e-9 && features == expected.1,
        "{site_id} in {sample}: ({ratio}, {features}), expected {expected:?}"
    );
    Ok(())
}

const S6: &str = "P00001_S6_UNIMOD:21_1";
const S16: &str = "P00001_S16_UNIMOD:21_1";
const T14: &str = "P00001_T14_UNIMOD:21_1";
const S16_2: &str = "P00001_S16_UNIMOD:21_2";
const T14_2: &str = "P00001_T14_UNIMOD:21_2";

#[test]
fn site_ratio_is_median_of_feature_ratios() -> TestResult {
    let fixture = Fixture::new()?;
    let (_, table) = run(&fixture.config(&["plex1", "plex2"], "none", "sites.tsv"))?;
    // Three precursors of S6 in plex1 (log2 1, 2, 4) and one in plex2.
    assert_cell(&table, S6, "S1", (2.0, 3))?;
    assert_cell(&table, S6, "S2", (0.0, 3))?;
    assert_cell(&table, S6, "S3", (3.0, 1))?;
    assert_cell(&table, S6, "S4", (0.0, 1))?;
    // Reference channels get no ratio of their own.
    assert!(table.iter().all(|row| row[6] != "ref1" && row[6] != "ref2"));
    let row = table.iter().find(|row| row[0] == S6).ok_or("no S6 row")?;
    assert_eq!(row[1..6], ["P00001", "S", "6", PHOSPHO, "1"]);
    Ok(())
}

#[test]
fn samples_are_median_centred() -> TestResult {
    let fixture = Fixture::new()?;
    let (_, table) = run(&fixture.config(&["plex1", "plex2"], "median", "sites.tsv"))?;
    // S1 feature ratios per site: S6 1, 2, 4; S16 1; T14 5; and 3 for both
    // sites of the doubly phosphorylated feature. Their median, 3, moves to 0.
    assert_cell(&table, S6, "S1", (-1.0, 3))?;
    assert_cell(&table, S16, "S1", (-2.0, 1))?;
    assert_cell(&table, T14, "S1", (2.0, 1))?;
    assert_cell(&table, T14_2, "S1", (0.0, 1))?;
    // S3 has a single feature ratio, which becomes 0.
    assert_cell(&table, S6, "S3", (0.0, 1))?;
    Ok(())
}

#[test]
fn multiplicity_keeps_sites_apart() -> TestResult {
    let fixture = Fixture::new()?;
    let (summary, table) = run(&fixture.config(&["plex1", "plex2"], "none", "sites.tsv"))?;
    // S16 alone (log2 1 and -1) and S16 with T14 (log2 3 and 0).
    assert_cell(&table, S16, "S1", (1.0, 1))?;
    assert_cell(&table, S16, "S2", (-1.0, 1))?;
    assert_cell(&table, S16_2, "S1", (3.0, 1))?;
    assert_cell(&table, S16_2, "S2", (0.0, 1))?;
    assert_cell(&table, T14, "S1", (5.0, 1))?;
    assert_cell(&table, T14_2, "S1", (3.0, 1))?;
    let row = table
        .iter()
        .find(|row| row[0] == T14_2)
        .ok_or("no T14 row")?;
    assert_eq!(row[1..6], ["P00001", "T", "14", PHOSPHO, "2"]);
    // S6, S16, T14, S16 doubly and T14 doubly.
    assert_eq!(summary.sites, 5);
    Ok(())
}

/// A localized feature with `quant_weight` 0 joins its site but gives no ratio.
#[test]
fn features_with_quant_weight_zero_give_no_ratio() -> TestResult {
    let fixture = Fixture::new()?;
    let batch = features_batch(&FEATURES)?;
    let weights = FEATURES.map(|f| {
        if matches!(f.feature_id, 2 | 3) {
            0.0
        } else {
            0.8
        }
    });
    let scores = StructArray::from(vec![(
        Arc::new(Field::new("quant_weight", DataType::Float64, true)),
        Arc::new(Float64Array::from(weights.to_vec())) as ArrayRef,
    )]);
    let schema = batch.schema();
    let weighted = RecordBatch::try_from_iter(
        schema
            .fields()
            .iter()
            .map(|field| field.name().clone())
            .zip(batch.columns().iter().cloned())
            .chain([("additional_scores".to_owned(), Arc::new(scores) as ArrayRef)]),
    )?;
    write_batch(&fixture.parquet, &weighted)?;
    let (summary, table) = run(&fixture.config(&["plex1", "plex2"], "none", "sites.tsv"))?;
    assert_cell(&table, S6, "S1", (1.0, 1))?;
    assert_cell(&table, S16, "S1", (1.0, 1))?;
    assert_eq!(summary.joined, 7);
    assert_eq!(summary.unjoined_localized, 0);
    Ok(())
}

#[test]
fn unjoined_runs_are_counted() -> TestResult {
    let fixture = Fixture::new()?;
    // plex2 features have no localization file; plex3 localizations have no
    // features, so no anchor protein either.
    let (summary, table) = run(&fixture.config(&["plex1", "plex3"], "none", "sites.tsv"))?;
    assert_eq!(summary.features, 8);
    assert_eq!(summary.joined, 6);
    assert_eq!(summary.unjoined, 2);
    assert_eq!(summary.unjoined_localized, 0);
    assert_eq!(summary.localization.no_anchor, 1);
    assert_eq!(summary.localization.psms, 7);
    assert!(table.iter().all(|row| row[6] == "S1" || row[6] == "S2"));
    Ok(())
}

#[test]
fn parquet_output_keeps_the_columns() -> TestResult {
    let fixture = Fixture::new()?;
    let tsv = fixture.config(&["plex1", "plex2"], "none", "sites.tsv");
    let parquet = fixture.config(&["plex1", "plex2"], "none", "sites.parquet");
    let (_, table) = run(&tsv)?;
    run_features_to_sites(&parquet)?;
    let reader = ParquetRecordBatchReaderBuilder::try_new(File::open(&parquet.output)?)?.build()?;
    let mut rows = 0;
    for batch in reader {
        let batch = batch?;
        let names = batch
            .schema()
            .fields()
            .iter()
            .map(|field| field.name().clone())
            .collect::<Vec<_>>();
        assert_eq!(names, HEADER);
        for column in ["position", "multiplicity", "n_features"] {
            assert_eq!(
                batch.schema().field_with_name(column)?.data_type(),
                &DataType::Int64,
                "{column}"
            );
        }
        rows += batch.num_rows();
    }
    assert_eq!(rows, table.len());
    Ok(())
}

#[test]
fn unreadable_feature_id_is_an_error() -> TestResult {
    let fixture = Fixture::new()?;
    let batch = features_batch(&FEATURES)?;
    let ids = [
        Arc::new(StringArray::from(vec!["1"; FEATURES.len()])) as ArrayRef,
        Arc::new(UInt64Array::from(vec![u64::MAX; FEATURES.len()])) as ArrayRef,
    ];
    for ids in ids {
        // The feature reader takes an unsupported type or an id beyond i64 as
        // no feature_id; features2sites then has nothing to join on.
        let replaced =
            RecordBatch::try_from_iter(batch.schema().fields().iter().zip(batch.columns()).map(
                |(field, column)| {
                    let column = if field.name() == "feature_id" {
                        ids.clone()
                    } else {
                        column.clone()
                    };
                    (field.name().clone(), column)
                },
            ))?;
        write_batch(&fixture.parquet, &replaced)?;
        let message = match run_features_to_sites(&fixture.config(&["plex1"], "none", "sites.tsv"))
        {
            Ok(_) => return Err("features without a readable feature_id must be an error".into()),
            Err(error) => error.to_string(),
        };
        assert!(message.contains("has no feature_id"), "{message}");
    }
    Ok(())
}
