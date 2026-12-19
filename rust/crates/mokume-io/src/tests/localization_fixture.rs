use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow::array::{
    ArrayRef, BooleanArray, Float64Array, Int32Array, Int64Array, ListArray, StringArray,
    StructArray,
};
use arrow::buffer::{NullBuffer, OffsetBuffer};
use arrow::datatypes::{DataType, Field, Fields};
use arrow::error::ArrowError;
use arrow::record_batch::RecordBatch;
use parquet::arrow::ArrowWriter;
use tempfile::TempDir;

use crate::localization::{
    LocalizationCounts, LocalizedSite, ModificationTargets, read_localized_sites,
};

pub(super) const PHOSPHO: &str = "UNIMOD:21";
pub(super) const ACETYL: &str = "UNIMOD:1";
pub(super) const GG: &str = "UNIMOD:121";
pub(super) const PROTEIN: &str = "sp|P00001|TEST_HUMAN";
// 1-based: M1 K2 A3 A4 A5 S6 G7 E8 A9 A10 V11 K12 R13 T14 P15 S16 Y17 E18 K19 L20
pub(super) const PROTEIN_SEQUENCE: &str = "MKAAASGEAAVKRTPSYEKL";

pub(super) struct Candidate {
    pub(super) position: i32,
    pub(super) amino_acid: &'static str,
    pub(super) accession: &'static str,
    pub(super) assigned: bool,
    pub(super) probability: Option<f64>,
    pub(super) local_flr: Option<f64>,
    pub(super) site_score: Option<f64>,
    pub(super) scores: Scores,
}

/// How a candidate's `scores` list is written.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Scores {
    /// The diagnostic-ion score plus any LucXor scores.
    Written,
    Null,
    Empty,
}

pub(super) fn candidate(
    position: i32,
    amino_acid: &'static str,
    accession: &'static str,
    assigned: bool,
    local_flr: Option<f64>,
) -> Candidate {
    Candidate {
        position,
        amino_acid,
        accession,
        assigned,
        probability: None,
        local_flr,
        site_score: None,
        scores: Scores::Written,
    }
}

pub(super) struct Psm {
    pub(super) feature_id: Option<i64>,
    pub(super) sequence: &'static str,
    pub(super) is_decoy: bool,
    pub(super) anchor_protein: Option<&'static str>,
    pub(super) candidates: Option<Vec<Candidate>>,
}

pub(super) fn psm(
    feature_id: i64,
    sequence: &'static str,
    anchor_protein: &'static str,
    candidates: Option<Vec<Candidate>>,
) -> Psm {
    Psm {
        feature_id: Some(feature_id),
        sequence,
        is_decoy: false,
        anchor_protein: Some(anchor_protein),
        candidates,
    }
}

fn score_fields() -> Fields {
    Fields::from(vec![
        Field::new("score_name", DataType::Utf8, false),
        Field::new("score_value", DataType::Float64, false),
        Field::new("higher_better", DataType::Boolean, true),
    ])
}

fn candidate_fields() -> Fields {
    let score = Arc::new(Field::new(
        "element",
        DataType::Struct(score_fields()),
        true,
    ));
    Fields::from(vec![
        Field::new("position", DataType::Int32, false),
        Field::new("amino_acid", DataType::Utf8, true),
        Field::new("name", DataType::Utf8, false),
        Field::new("accession", DataType::Utf8, true),
        Field::new("mass_delta", DataType::Float64, true),
        Field::new("probability", DataType::Float64, true),
        Field::new("assigned", DataType::Boolean, false),
        Field::new("alternative_group", DataType::Int32, true),
        Field::new("scores", DataType::List(score), true),
    ])
}

fn score_structs(
    score_names: Vec<&str>,
    score_values: Vec<f64>,
) -> Result<StructArray, ArrowError> {
    let higher_better = score_names
        .iter()
        .map(|name| Some(*name == "onsite_diagnostic_ions"))
        .collect::<BooleanArray>();
    StructArray::try_new(
        score_fields(),
        vec![
            Arc::new(StringArray::from(score_names)) as ArrayRef,
            Arc::new(Float64Array::from(score_values)) as ArrayRef,
            Arc::new(higher_better) as ArrayRef,
        ],
        None,
    )
}

fn candidate_scores(all: &[&Candidate]) -> Result<ListArray, ArrowError> {
    let mut score_names = Vec::new();
    let mut score_values = Vec::new();
    let mut score_lengths = Vec::new();
    for candidate in all {
        if candidate.scores != Scores::Written {
            score_lengths.push(0);
            continue;
        }
        score_names.push("onsite_diagnostic_ions");
        score_values.push(0.0);
        if let Some(flr) = candidate.local_flr {
            score_names.push("onsite_lucxor_local_flr");
            score_values.push(flr);
        }
        if let Some(score) = candidate.site_score {
            score_names.push("onsite_lucxor_site_score");
            score_values.push(score);
        }
        score_lengths.push(
            1 + usize::from(candidate.local_flr.is_some())
                + usize::from(candidate.site_score.is_some()),
        );
    }
    let scores = score_structs(score_names, score_values)?;
    ListArray::try_new(
        Arc::new(Field::new(
            "element",
            DataType::Struct(score_fields()),
            true,
        )),
        OffsetBuffer::from_lengths(score_lengths),
        Arc::new(scores),
        Some(NullBuffer::from(
            all.iter()
                .map(|candidate| candidate.scores != Scores::Null)
                .collect::<Vec<_>>(),
        )),
    )
}

fn candidate_structs(all: &[&Candidate]) -> Result<StructArray, ArrowError> {
    let scores = candidate_scores(all)?;
    let name = |accession: &str| match accession {
        PHOSPHO => "Phospho",
        ACETYL => "Acetyl",
        _ => "Other",
    };
    StructArray::try_new(
        candidate_fields(),
        vec![
            Arc::new(Int32Array::from(
                all.iter().map(|c| c.position).collect::<Vec<_>>(),
            )) as ArrayRef,
            Arc::new(StringArray::from(
                all.iter().map(|c| c.amino_acid).collect::<Vec<_>>(),
            )) as ArrayRef,
            Arc::new(StringArray::from(
                all.iter().map(|c| name(c.accession)).collect::<Vec<_>>(),
            )) as ArrayRef,
            Arc::new(StringArray::from(
                all.iter().map(|c| c.accession).collect::<Vec<_>>(),
            )) as ArrayRef,
            Arc::new(Float64Array::from(vec![79.966331; all.len()])) as ArrayRef,
            Arc::new(Float64Array::from(
                all.iter().map(|c| c.probability).collect::<Vec<_>>(),
            )) as ArrayRef,
            Arc::new(BooleanArray::from(
                all.iter().map(|c| c.assigned).collect::<Vec<_>>(),
            )) as ArrayRef,
            Arc::new(Int32Array::from(vec![1; all.len()])) as ArrayRef,
            Arc::new(scores) as ArrayRef,
        ],
        None,
    )
}

/// A candidate list in the shape onsite writes: every candidate carries a
/// diagnostic-ion score, and the local FLR and site score only when LucXor chose
/// between placements.
fn candidates_column(psms: &[Psm]) -> Result<ArrayRef, Box<dyn std::error::Error>> {
    let all = psms
        .iter()
        .flat_map(|psm| psm.candidates.iter().flatten())
        .collect::<Vec<_>>();

    let candidates = candidate_structs(&all)?;
    let list = ListArray::try_new(
        Arc::new(Field::new(
            "element",
            DataType::Struct(candidate_fields()),
            true,
        )),
        OffsetBuffer::from_lengths(
            psms.iter()
                .map(|psm| psm.candidates.as_ref().map_or(0, Vec::len)),
        ),
        Arc::new(candidates),
        Some(NullBuffer::from(
            psms.iter()
                .map(|psm| psm.candidates.is_some())
                .collect::<Vec<_>>(),
        )),
    )?;
    Ok(Arc::new(list))
}

pub(super) fn write_psms(
    directory: &Path,
    name: &str,
    psms: &[Psm],
) -> Result<PathBuf, Box<dyn std::error::Error>> {
    write_batch(directory, name, &psms_batch(psms)?)
}

pub(super) fn psms_batch(psms: &[Psm]) -> Result<RecordBatch, Box<dyn std::error::Error>> {
    Ok(RecordBatch::try_from_iter([
        (
            // The 1-based row number.
            "psm_id",
            Arc::new(Int64Array::from_iter_values(
                (1_i64..).zip(psms).map(|(id, _)| id),
            )) as ArrayRef,
        ),
        (
            "feature_id",
            Arc::new(Int64Array::from(
                psms.iter().map(|psm| psm.feature_id).collect::<Vec<_>>(),
            )) as ArrayRef,
        ),
        (
            "peptidoform",
            Arc::new(StringArray::from(
                psms.iter().map(|psm| psm.sequence).collect::<Vec<_>>(),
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
            Arc::new(BooleanArray::from(
                psms.iter().map(|psm| psm.is_decoy).collect::<Vec<_>>(),
            )) as ArrayRef,
        ),
        (
            "run_file_name",
            Arc::new(StringArray::from(vec!["run-a"; psms.len()])) as ArrayRef,
        ),
        (
            "anchor_protein",
            Arc::new(StringArray::from(
                psms.iter()
                    .map(|psm| psm.anchor_protein)
                    .collect::<Vec<_>>(),
            )) as ArrayRef,
        ),
        ("modification_candidates", candidates_column(psms)?),
    ])?)
}

pub(super) fn write_batch(
    directory: &Path,
    name: &str,
    batch: &RecordBatch,
) -> Result<PathBuf, Box<dyn std::error::Error>> {
    let path = directory.join(name);
    let mut writer = ArrowWriter::try_new(File::create(&path)?, batch.schema(), None)?;
    writer.write(batch)?;
    writer.close()?;
    Ok(path)
}

pub(super) fn write_fasta(
    directory: &Path,
    entries: &[(&str, &str)],
) -> Result<PathBuf, Box<dyn std::error::Error>> {
    let path = directory.join("proteins.fasta");
    let text = entries
        .iter()
        .map(|(header, sequence)| {
            // Split the sequence over two lines, as FASTA files usually wrap.
            let (head, tail) = sequence.split_at(sequence.len() / 2);
            format!(">{header} test protein OS=Homo sapiens\n{head}\n{tail}\n")
        })
        .collect::<String>();
    std::fs::write(&path, text)?;
    Ok(path)
}

pub(super) type Outcome = (Vec<LocalizedSite>, LocalizationCounts);

pub(super) fn localize(
    psms: &[Psm],
    modifications: &[&str],
) -> Result<Outcome, Box<dyn std::error::Error>> {
    let directory = TempDir::new()?;
    let file = write_psms(directory.path(), "run-a.psm.parquet", psms)?;
    let fasta = write_fasta(directory.path(), &[(PROTEIN, PROTEIN_SEQUENCE)])?;
    let modifications = modifications
        .iter()
        .map(|modification| (*modification).to_owned())
        .collect::<Vec<_>>();
    Ok(read_localized_sites(
        &[file],
        &fasta,
        &unread_features(directory.path()),
        &modifications,
        &ModificationTargets::default(),
        0.01,
        0.75,
    )?)
}

/// Localizes the phospho of one file whose PSMs carry their anchor protein and
/// `feature_id`, at the default cuts.
pub(super) fn localize_file(
    file: PathBuf,
    fasta: &Path,
    directory: &Path,
) -> Result<Outcome, Box<dyn std::error::Error>> {
    Ok(read_localized_sites(
        &[file],
        fasta,
        &unread_features(directory),
        &[PHOSPHO.to_owned()],
        &ModificationTargets::default(),
        0.01,
        0.75,
    )?)
}

/// A feature parquet path that does not exist: never read, because every PSM
/// carries its anchor protein and `feature_id`.
pub(super) fn unread_features(directory: &Path) -> PathBuf {
    directory.join("unread.feature.parquet")
}

/// One row of a QPX feature parquet: `feature_id`, `anchor_protein` and `psm_ids`.
pub(super) type Feature = (i64, Option<&'static str>, Option<Vec<i64>>);

/// A feature parquet; `psm_ids` is written only when `with_psm_ids`.
pub(super) fn write_features(
    directory: &Path,
    features: &[Feature],
    with_psm_ids: bool,
) -> Result<PathBuf, Box<dyn std::error::Error>> {
    let mut columns = vec![
        (
            "feature_id",
            Arc::new(Int64Array::from_iter_values(
                features.iter().map(|feature| feature.0),
            )) as ArrayRef,
        ),
        (
            "anchor_protein",
            Arc::new(StringArray::from(
                features.iter().map(|feature| feature.1).collect::<Vec<_>>(),
            )) as ArrayRef,
        ),
    ];
    if with_psm_ids {
        let psm_ids = ListArray::from_iter_primitive::<arrow::datatypes::Int64Type, _, _>(
            features
                .iter()
                .map(|feature| feature.2.as_ref().map(|ids| ids.iter().copied().map(Some))),
        );
        columns.push(("psm_ids", Arc::new(psm_ids) as ArrayRef));
    }
    write_batch(
        directory,
        "features.feature.parquet",
        &RecordBatch::try_from_iter(columns)?,
    )
}

pub(super) fn site(
    feature_id: i64,
    residue: char,
    position: u32,
    modification: &str,
    multiplicity: u8,
) -> LocalizedSite {
    LocalizedSite {
        feature_id,
        protein: "P00001".to_owned(),
        residue,
        position,
        modification: modification.to_owned(),
        multiplicity,
    }
}
