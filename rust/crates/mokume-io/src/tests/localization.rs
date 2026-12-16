use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow::array::{
    ArrayRef, BooleanArray, Float64Array, Int32Array, Int64Array, ListArray, StringArray,
    StructArray,
};
use arrow::buffer::{NullBuffer, OffsetBuffer};
use arrow::datatypes::{DataType, Field, Fields};
use arrow::record_batch::RecordBatch;
use parquet::arrow::ArrowWriter;
use tempfile::TempDir;

use crate::localization::{LocalizationCounts, LocalizedSite, read_localized_sites};

const PHOSPHO: &str = "UNIMOD:21";
const ACETYL: &str = "UNIMOD:1";
const GG: &str = "UNIMOD:121";
const NAN: f64 = f64::NAN;
const PROTEIN: &str = "sp|P00001|TEST_HUMAN";
// 1-based: M1 K2 A3 A4 A5 S6 G7 E8 A9 A10 V11 K12 R13 T14 P15 S16 Y17 E18 K19 L20
const PROTEIN_SEQUENCE: &str = "MKAAASGEAAVKRTPSYEKL";

struct Candidate {
    position: i32,
    amino_acid: &'static str,
    accession: &'static str,
    assigned: bool,
    local_flr: Option<f64>,
    site_score: Option<f64>,
    scores: Scores,
}

/// How a candidate's `scores` list is written.
#[derive(Clone, Copy, PartialEq)]
enum Scores {
    /// The diagnostic-ion score plus any LucXor scores.
    Written,
    Null,
    Empty,
}

fn candidate(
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
        local_flr,
        site_score: None,
        scores: Scores::Written,
    }
}

struct Psm {
    feature_id: Option<i64>,
    sequence: &'static str,
    is_decoy: bool,
    anchor_protein: &'static str,
    candidates: Option<Vec<Candidate>>,
}

fn psm(
    feature_id: i64,
    sequence: &'static str,
    anchor_protein: &'static str,
    candidates: Option<Vec<Candidate>>,
) -> Psm {
    Psm {
        feature_id: Some(feature_id),
        sequence,
        is_decoy: false,
        anchor_protein,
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

/// A candidate list in the shape onsite writes: every candidate carries a
/// diagnostic-ion score, and the local FLR and site score only when LucXor chose
/// between placements.
fn candidates_column(psms: &[Psm]) -> Result<ArrayRef, Box<dyn std::error::Error>> {
    let all = psms
        .iter()
        .flat_map(|psm| psm.candidates.iter().flatten())
        .collect::<Vec<_>>();

    let mut score_names = Vec::new();
    let mut score_values = Vec::new();
    let mut score_lengths = Vec::new();
    for candidate in &all {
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
    let higher_better = score_names
        .iter()
        .map(|name| Some(*name == "onsite_diagnostic_ions"))
        .collect::<BooleanArray>();
    let scores = StructArray::try_new(
        score_fields(),
        vec![
            Arc::new(StringArray::from(score_names)) as ArrayRef,
            Arc::new(Float64Array::from(score_values)) as ArrayRef,
            Arc::new(higher_better) as ArrayRef,
        ],
        None,
    )?;
    let scores = ListArray::try_new(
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
    )?;

    let name = |accession: &str| match accession {
        PHOSPHO => "Phospho",
        ACETYL => "Acetyl",
        _ => "Other",
    };
    let candidates = StructArray::try_new(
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
            Arc::new(Float64Array::from(vec![0.99; all.len()])) as ArrayRef,
            Arc::new(BooleanArray::from(
                all.iter().map(|c| c.assigned).collect::<Vec<_>>(),
            )) as ArrayRef,
            Arc::new(Int32Array::from(vec![1; all.len()])) as ArrayRef,
            Arc::new(scores) as ArrayRef,
        ],
        None,
    )?;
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

fn write_psms(
    directory: &Path,
    name: &str,
    psms: &[Psm],
) -> Result<PathBuf, Box<dyn std::error::Error>> {
    write_batch(directory, name, &psms_batch(psms)?)
}

fn psms_batch(psms: &[Psm]) -> Result<RecordBatch, Box<dyn std::error::Error>> {
    Ok(RecordBatch::try_from_iter([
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

fn write_batch(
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

fn write_fasta(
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

type Outcome = (Vec<LocalizedSite>, LocalizationCounts);

fn localize(psms: &[Psm], modifications: &[&str]) -> Result<Outcome, Box<dyn std::error::Error>> {
    let directory = TempDir::new()?;
    let file = write_psms(directory.path(), "run-a.psm.parquet", psms)?;
    let fasta = write_fasta(directory.path(), &[(PROTEIN, PROTEIN_SEQUENCE)])?;
    let modifications = modifications
        .iter()
        .map(|modification| (*modification).to_owned())
        .collect::<Vec<_>>();
    Ok(read_localized_sites(&[file], &fasta, &modifications, 0.01)?)
}

fn site(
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

#[test]
fn single_placement_is_localized() -> Result<(), Box<dyn std::error::Error>> {
    let (sites, counts) = localize(
        &[
            // SGEAAVK starts at protein residue 6; the phospho on peptide residue 1 is S6.
            psm(
                1,
                "SGEAAVK",
                PROTEIN,
                Some(vec![candidate(1, "S", PHOSPHO, true, None)]),
            ),
            psm(2, "AAASGEAAVK", PROTEIN, None),
        ],
        &[PHOSPHO],
    )?;
    assert_eq!(sites, vec![site(1, 'S', 6, PHOSPHO, 1)]);
    assert_eq!(counts.psms, 2);
    assert_eq!(counts.not_localized, 0);
    Ok(())
}

#[test]
fn local_flr_above_cut_is_dropped() -> Result<(), Box<dyn std::error::Error>> {
    let (sites, counts) = localize(
        &[
            // TPSYEK starts at T14: candidates S16 (assigned) and T14 (alternative).
            psm(
                1,
                "TPSYEK",
                PROTEIN,
                Some(vec![
                    candidate(1, "T", PHOSPHO, false, Some(0.005)),
                    candidate(3, "S", PHOSPHO, true, Some(0.005)),
                ]),
            ),
            psm(
                2,
                "TPSYEK",
                PROTEIN,
                Some(vec![
                    candidate(1, "T", PHOSPHO, true, Some(0.05)),
                    candidate(3, "S", PHOSPHO, false, Some(0.05)),
                ]),
            ),
        ],
        &[PHOSPHO],
    )?;
    assert_eq!(sites, vec![site(1, 'S', 16, PHOSPHO, 1)]);
    assert_eq!(counts.not_localized, 1);
    Ok(())
}

#[test]
fn one_failing_site_drops_the_psm() -> Result<(), Box<dyn std::error::Error>> {
    let (sites, counts) = localize(
        &[
            psm(
                1,
                "TPSYEK",
                PROTEIN,
                Some(vec![
                    candidate(1, "T", PHOSPHO, true, None),
                    candidate(3, "S", PHOSPHO, true, Some(0.2)),
                ]),
            ),
            psm(
                2,
                "SGEAAVK",
                PROTEIN,
                Some(vec![candidate(1, "S", PHOSPHO, true, Some(0.001))]),
            ),
        ],
        &[PHOSPHO],
    )?;
    assert_eq!(sites, vec![site(2, 'S', 6, PHOSPHO, 1)]);
    assert_eq!(counts.not_localized, 1);
    Ok(())
}

#[test]
fn two_site_peptidoform_has_multiplicity_2() -> Result<(), Box<dyn std::error::Error>> {
    let (sites, counts) = localize(
        &[
            psm(
                1,
                "TPSYEK",
                PROTEIN,
                Some(vec![
                    candidate(1, "T", PHOSPHO, false, Some(0.001)),
                    candidate(3, "S", PHOSPHO, true, Some(0.001)),
                    candidate(4, "Y", PHOSPHO, true, Some(0.001)),
                ]),
            ),
            // Four sites: multiplicity is capped at 3.
            psm(
                2,
                "TPSYEK",
                PROTEIN,
                Some(vec![
                    candidate(1, "T", PHOSPHO, true, None),
                    candidate(3, "S", PHOSPHO, true, None),
                    candidate(4, "Y", PHOSPHO, true, None),
                    candidate(6, "K", PHOSPHO, true, None),
                ]),
            ),
        ],
        &[PHOSPHO],
    )?;
    assert_eq!(
        sites,
        vec![
            site(1, 'S', 16, PHOSPHO, 2),
            site(1, 'Y', 17, PHOSPHO, 2),
            site(2, 'T', 14, PHOSPHO, 3),
            site(2, 'S', 16, PHOSPHO, 3),
            site(2, 'Y', 17, PHOSPHO, 3),
            site(2, 'K', 19, PHOSPHO, 3),
        ]
    );
    assert_eq!(counts.psms, 2);
    Ok(())
}

#[test]
fn repeated_peptide_takes_first_occurrence() -> Result<(), Box<dyn std::error::Error>> {
    let directory = TempDir::new()?;
    let file = write_psms(
        directory.path(),
        "run-a.psm.parquet",
        &[
            psm(
                1,
                "PEPSK",
                "sp|P00002|REPEAT_HUMAN",
                Some(vec![candidate(4, "S", PHOSPHO, true, None)]),
            ),
            psm(
                2,
                "SGEAAVK",
                PROTEIN,
                Some(vec![candidate(1, "S", PHOSPHO, true, None)]),
            ),
        ],
    )?;
    // PEPSK occurs at residues 3-7 and again at 10-14.
    let fasta = write_fasta(
        directory.path(),
        &[
            (PROTEIN, PROTEIN_SEQUENCE),
            ("sp|P00002|REPEAT_HUMAN", "MAPEPSKGGPEPSKR"),
        ],
    )?;
    let (sites, counts) = read_localized_sites(&[file], &fasta, &[PHOSPHO.to_owned()], 0.01)?;
    assert_eq!(
        sites,
        vec![
            LocalizedSite {
                protein: "P00002".to_owned(),
                ..site(1, 'S', 6, PHOSPHO, 1)
            },
            site(2, 'S', 6, PHOSPHO, 1),
        ]
    );
    assert_eq!(counts.repeated_peptide, 1);
    Ok(())
}

#[test]
fn protein_missing_from_fasta_is_dropped() -> Result<(), Box<dyn std::error::Error>> {
    let (sites, counts) = localize(
        &[
            psm(
                1,
                "SGEAAVK",
                "sp|Q99999|ABSENT_HUMAN",
                Some(vec![candidate(1, "S", PHOSPHO, true, None)]),
            ),
            psm(
                2,
                "SGEAAVK",
                PROTEIN,
                Some(vec![candidate(1, "S", PHOSPHO, true, None)]),
            ),
        ],
        &[PHOSPHO],
    )?;
    assert_eq!(sites, vec![site(2, 'S', 6, PHOSPHO, 1)]);
    assert_eq!(counts.protein_missing, 1);
    Ok(())
}

#[test]
fn decoys_are_skipped() -> Result<(), Box<dyn std::error::Error>> {
    let (sites, counts) = localize(
        &[
            Psm {
                is_decoy: true,
                ..psm(
                    1,
                    "SGEAAVK",
                    PROTEIN,
                    Some(vec![candidate(1, "S", PHOSPHO, true, None)]),
                )
            },
            psm(
                2,
                "SGEAAVK",
                PROTEIN,
                Some(vec![candidate(1, "S", PHOSPHO, true, None)]),
            ),
        ],
        &[PHOSPHO],
    )?;
    assert_eq!(sites, vec![site(2, 'S', 6, PHOSPHO, 1)]);
    assert_eq!(counts.psms, 2);
    assert_eq!(counts.decoys, 1);
    Ok(())
}

#[test]
fn unknown_modification_is_an_error() -> Result<(), Box<dyn std::error::Error>> {
    let result = localize(
        &[
            psm(
                1,
                "SGEAAVK",
                PROTEIN,
                Some(vec![candidate(1, "S", PHOSPHO, true, None)]),
            ),
            psm(2, "SGEAAVK", PROTEIN, None),
        ],
        &[PHOSPHO, "UNIMOD:999"],
    );
    let message = match result {
        Ok(_) => return Err("an absent modification must be an error".into()),
        Err(error) => error.to_string(),
    };
    assert!(message.contains("UNIMOD:999"), "{message}");
    assert!(!message.contains(PHOSPHO), "{message}");
    Ok(())
}

#[test]
fn il_equivalent_peptide_maps_to_protein() -> Result<(), Box<dyn std::error::Error>> {
    let directory = TempDir::new()?;
    // The search writes I as L: ALDSPEK is AIDSPEK at residues 3-9 of the protein.
    let file = write_psms(
        directory.path(),
        "run-a.psm.parquet",
        &[
            psm(
                1,
                "ALDSPEK",
                "sp|P00003|ISO_HUMAN",
                Some(vec![candidate(4, "S", PHOSPHO, true, None)]),
            ),
            psm(
                2,
                "ALDSPEK",
                "sp|P00003|ISO_HUMAN",
                Some(vec![candidate(2, "L", PHOSPHO, true, None)]),
            ),
        ],
    )?;
    let fasta = write_fasta(directory.path(), &[("sp|P00003|ISO_HUMAN", "MKAIDSPEKR")])?;
    let (sites, counts) = read_localized_sites(&[file], &fasta, &[PHOSPHO.to_owned()], 0.01)?;
    let protein = |site: LocalizedSite| LocalizedSite {
        protein: "P00003".to_owned(),
        ..site
    };
    // The residue comes from the protein sequence, so position 4 is I, not L.
    assert_eq!(
        sites,
        vec![
            protein(site(1, 'S', 6, PHOSPHO, 1)),
            protein(site(2, 'I', 4, PHOSPHO, 1)),
        ]
    );
    assert_eq!(counts.protein_missing, 0);
    Ok(())
}

#[test]
fn multiplicity_is_per_modification() -> Result<(), Box<dyn std::error::Error>> {
    let (sites, _) = localize(
        &[
            // One acetyl and one GG site: each is the only site of its modification.
            psm(
                1,
                "MKAAASGEAAVK",
                PROTEIN,
                Some(vec![
                    candidate(2, "K", ACETYL, true, None),
                    candidate(12, "K", GG, true, None),
                ]),
            ),
            // Two acetyl sites and one GG site.
            psm(
                2,
                "MKAAASGEAAVKR",
                PROTEIN,
                Some(vec![
                    candidate(2, "K", ACETYL, true, None),
                    candidate(12, "K", ACETYL, true, None),
                    candidate(1, "M", GG, true, None),
                ]),
            ),
        ],
        &[ACETYL, GG],
    )?;
    assert_eq!(
        sites,
        vec![
            site(1, 'K', 2, ACETYL, 1),
            site(1, 'K', 12, GG, 1),
            site(2, 'M', 1, GG, 1),
            site(2, 'K', 2, ACETYL, 2),
            site(2, 'K', 12, ACETYL, 2),
        ]
    );
    Ok(())
}

fn scored(candidate: Candidate, site_score: f64) -> Candidate {
    Candidate {
        site_score: Some(site_score),
        ..candidate
    }
}

#[test]
fn lucxor_best_placement_overrides_assigned() -> Result<(), Box<dyn std::error::Error>> {
    let (sites, _) = localize(
        &[
            // The assigned S16 is the original placement; LucXor ranks T14 first.
            psm(
                1,
                "TPSYEK",
                PROTEIN,
                Some(vec![
                    scored(candidate(1, "T", PHOSPHO, false, Some(0.001)), 2.5),
                    scored(candidate(3, "S", PHOSPHO, true, Some(0.001)), -2.5),
                    scored(candidate(4, "Y", PHOSPHO, false, Some(0.001)), -7.0),
                ]),
            ),
            // Tied site scores keep the assigned placement.
            psm(
                2,
                "TPSYEK",
                PROTEIN,
                Some(vec![
                    scored(candidate(1, "T", PHOSPHO, false, Some(0.001)), 0.0),
                    scored(candidate(3, "S", PHOSPHO, true, Some(0.001)), 0.0),
                ]),
            ),
        ],
        &[PHOSPHO],
    )?;
    assert_eq!(
        sites,
        vec![site(1, 'T', 14, PHOSPHO, 1), site(2, 'S', 16, PHOSPHO, 1)]
    );
    Ok(())
}

#[test]
fn flr_is_read_over_all_candidates_of_a_scored_modification()
-> Result<(), Box<dyn std::error::Error>> {
    let (sites, counts) = localize(
        &[
            // LucXor scored the PSM: the FLR sits on the assigned S only, and the top-ranked
            // T carries a site score but no FLR. The PSM-level FLR (0.2) fails the cut.
            psm(
                1,
                "TPSYEK",
                PROTEIN,
                Some(vec![
                    scored(candidate(1, "T", PHOSPHO, false, None), 2.0),
                    scored(candidate(3, "S", PHOSPHO, true, Some(0.2)), -2.0),
                ]),
            ),
            // Site scores but no FLR anywhere: not localized either.
            psm(
                2,
                "TPSYEK",
                PROTEIN,
                Some(vec![
                    scored(candidate(1, "T", PHOSPHO, true, None), 2.0),
                    scored(candidate(3, "S", PHOSPHO, false, None), -2.0),
                ]),
            ),
        ],
        &[PHOSPHO],
    )?;
    assert_eq!(sites, Vec::new());
    assert_eq!(counts.not_localized, 2);
    Ok(())
}

#[test]
fn prefixed_accessions_stay_apart() -> Result<(), Box<dyn std::error::Error>> {
    let directory = TempDir::new()?;
    let file = write_psms(
        directory.path(),
        "run-a.psm.parquet",
        &[
            psm(
                1,
                "SGEAAVK",
                "CON_sp|P00002|X",
                Some(vec![candidate(1, "S", PHOSPHO, true, None)]),
            ),
            psm(
                2,
                "SGEAAVK",
                "CON_sp|P00003|Y",
                Some(vec![candidate(1, "S", PHOSPHO, true, None)]),
            ),
        ],
    )?;
    let fasta = write_fasta(
        directory.path(),
        &[
            ("CON_sp|P00002|X", "MSGEAAVKR"),
            ("CON_sp|P00003|Y", "MKKKSGEAAVKR"),
        ],
    )?;
    let (sites, counts) = read_localized_sites(&[file], &fasta, &[PHOSPHO.to_owned()], 0.01)?;
    assert_eq!(
        sites,
        vec![
            LocalizedSite {
                protein: "CON_P00002".to_owned(),
                ..site(1, 'S', 2, PHOSPHO, 1)
            },
            LocalizedSite {
                protein: "CON_P00003".to_owned(),
                ..site(2, 'S', 5, PHOSPHO, 1)
            },
        ]
    );
    assert_eq!(counts.protein_missing, 0);
    Ok(())
}

#[test]
fn null_or_empty_scores_are_a_single_placement() -> Result<(), Box<dyn std::error::Error>> {
    let (sites, counts) = localize(
        &[
            psm(
                1,
                "SGEAAVK",
                PROTEIN,
                Some(vec![Candidate {
                    scores: Scores::Null,
                    ..candidate(1, "S", PHOSPHO, true, None)
                }]),
            ),
            psm(
                2,
                "SGEAAVK",
                PROTEIN,
                Some(vec![Candidate {
                    scores: Scores::Empty,
                    ..candidate(1, "S", PHOSPHO, true, None)
                }]),
            ),
        ],
        &[PHOSPHO],
    )?;
    assert_eq!(
        sites,
        vec![site(1, 'S', 6, PHOSPHO, 1), site(2, 'S', 6, PHOSPHO, 1)]
    );
    assert_eq!(counts.not_localized, 0);
    Ok(())
}

#[test]
fn one_failing_modification_drops_the_psm() -> Result<(), Box<dyn std::error::Error>> {
    let (sites, counts) = localize(
        &[
            // The acetyl site passes, the GG site fails: the PSM is dropped.
            psm(
                1,
                "MKAAASGEAAVK",
                PROTEIN,
                Some(vec![
                    candidate(2, "K", ACETYL, true, Some(0.001)),
                    candidate(12, "K", ACETYL, false, Some(0.001)),
                    candidate(12, "K", GG, true, Some(0.3)),
                    candidate(2, "K", GG, false, Some(0.3)),
                ]),
            ),
            psm(
                2,
                "MKAAASGEAAVK",
                PROTEIN,
                Some(vec![candidate(2, "K", ACETYL, true, None)]),
            ),
        ],
        &[ACETYL, GG],
    )?;
    assert_eq!(sites, vec![site(2, 'K', 2, ACETYL, 1)]);
    assert_eq!(counts.not_localized, 1);
    Ok(())
}

#[test]
fn nan_local_flr_is_not_localized() -> Result<(), Box<dyn std::error::Error>> {
    let (sites, counts) = localize(
        &[
            psm(
                1,
                "TPSYEK",
                PROTEIN,
                Some(vec![
                    candidate(1, "T", PHOSPHO, false, Some(NAN)),
                    candidate(3, "S", PHOSPHO, true, Some(NAN)),
                ]),
            ),
            psm(
                2,
                "SGEAAVK",
                PROTEIN,
                Some(vec![candidate(1, "S", PHOSPHO, true, None)]),
            ),
        ],
        &[PHOSPHO],
    )?;
    assert_eq!(sites, vec![site(2, 'S', 6, PHOSPHO, 1)]);
    assert_eq!(counts.not_localized, 1);
    Ok(())
}

#[test]
fn unscored_multi_candidate_is_not_localized() -> Result<(), Box<dyn std::error::Error>> {
    let (sites, counts) = localize(
        &[
            // Two possible placements and no LucXor score: the placement is unknown.
            psm(
                1,
                "TPSYEK",
                PROTEIN,
                Some(vec![
                    candidate(1, "T", PHOSPHO, false, None),
                    candidate(3, "S", PHOSPHO, true, None),
                ]),
            ),
            // One possible placement: localized without a score.
            psm(
                2,
                "SGEAAVK",
                PROTEIN,
                Some(vec![candidate(1, "S", PHOSPHO, true, None)]),
            ),
        ],
        &[PHOSPHO],
    )?;
    assert_eq!(sites, vec![site(2, 'S', 6, PHOSPHO, 1)]);
    assert_eq!(counts.not_localized, 1);
    Ok(())
}

#[test]
fn terminal_candidates_yield_no_site() -> Result<(), Box<dyn std::error::Error>> {
    let (sites, counts) = localize(
        &[
            // A peptide N-terminal acetyl next to a K acetyl: only K12 is a site, and the
            // terminal candidate does not raise its multiplicity.
            psm(
                1,
                "SGEAAVK",
                PROTEIN,
                Some(vec![
                    candidate(0, "N-term", ACETYL, true, None),
                    candidate(7, "K", ACETYL, true, None),
                ]),
            ),
            // A C-terminal candidate alone: localized, but no site.
            psm(
                2,
                "SGEAAVK",
                PROTEIN,
                Some(vec![candidate(8, "C-term", ACETYL, true, None)]),
            ),
            // The terminal candidate's FLR still gates the PSM.
            psm(
                3,
                "SGEAAVK",
                PROTEIN,
                Some(vec![
                    candidate(0, "N-term", ACETYL, true, Some(0.3)),
                    candidate(7, "K", ACETYL, true, Some(0.001)),
                ]),
            ),
        ],
        &[ACETYL],
    )?;
    assert_eq!(sites, vec![site(1, 'K', 12, ACETYL, 1)]);
    assert_eq!(counts.not_localized, 1);
    Ok(())
}

#[test]
fn null_feature_id_is_skipped_and_counted() -> Result<(), Box<dyn std::error::Error>> {
    let (sites, counts) = localize(
        &[
            Psm {
                feature_id: None,
                ..psm(
                    1,
                    "SGEAAVK",
                    PROTEIN,
                    Some(vec![candidate(1, "S", PHOSPHO, true, None)]),
                )
            },
            psm(
                2,
                "SGEAAVK",
                PROTEIN,
                Some(vec![candidate(1, "S", PHOSPHO, true, None)]),
            ),
        ],
        &[PHOSPHO],
    )?;
    assert_eq!(sites, vec![site(2, 'S', 6, PHOSPHO, 1)]);
    assert_eq!(counts.no_feature, 1);
    assert_eq!(counts.psms, 2);
    Ok(())
}

#[test]
fn missing_feature_id_column_is_an_error() -> Result<(), Box<dyn std::error::Error>> {
    let directory = TempDir::new()?;
    let mut batch = psms_batch(&[psm(
        1,
        "SGEAAVK",
        PROTEIN,
        Some(vec![candidate(1, "S", PHOSPHO, true, None)]),
    )])?;
    batch.remove_column(batch.schema().index_of("feature_id")?);
    let file = write_batch(directory.path(), "run-a.psm.parquet", &batch)?;
    let fasta = write_fasta(directory.path(), &[(PROTEIN, PROTEIN_SEQUENCE)])?;
    let message = match read_localized_sites(&[file], &fasta, &[PHOSPHO.to_owned()], 0.01) {
        Ok(_) => return Err("a file without feature_id must be an error".into()),
        Err(error) => error.to_string(),
    };
    assert!(message.contains("feature_id"), "{message}");
    Ok(())
}

#[test]
fn conflicting_localizations_are_counted() -> Result<(), Box<dyn std::error::Error>> {
    let (sites, counts) = localize(
        &[
            // Feature 1: one PSM places the phospho on S16, another on T14.
            psm(
                1,
                "TPSYEK",
                PROTEIN,
                Some(vec![candidate(3, "S", PHOSPHO, true, None)]),
            ),
            psm(
                1,
                "TPSYEK",
                PROTEIN,
                Some(vec![candidate(1, "T", PHOSPHO, true, None)]),
            ),
            // Feature 2: a doubly phosphorylated peptidoform seen twice, not a conflict.
            psm(
                2,
                "TPSYEK",
                PROTEIN,
                Some(vec![
                    candidate(1, "T", PHOSPHO, true, None),
                    candidate(3, "S", PHOSPHO, true, None),
                ]),
            ),
            psm(
                2,
                "TPSYEK",
                PROTEIN,
                Some(vec![
                    candidate(1, "T", PHOSPHO, true, None),
                    candidate(3, "S", PHOSPHO, true, None),
                ]),
            ),
            // Feature 3: the same site twice.
            psm(
                3,
                "SGEAAVK",
                PROTEIN,
                Some(vec![candidate(1, "S", PHOSPHO, true, None)]),
            ),
            psm(
                3,
                "SGEAAVK",
                PROTEIN,
                Some(vec![candidate(1, "S", PHOSPHO, true, None)]),
            ),
        ],
        &[PHOSPHO],
    )?;
    assert_eq!(counts.conflicting_features, 1);
    assert!(sites.contains(&site(1, 'S', 16, PHOSPHO, 1)));
    assert!(sites.contains(&site(1, 'T', 14, PHOSPHO, 1)));
    Ok(())
}
