//! Modifications a PSM lists in `modifications` without candidates, placed when the
//! SDRF modification parameters leave them a single possible position.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow::array::{Array, ArrayRef, Int32Array, ListArray, StringArray, StructArray};
use arrow::buffer::OffsetBuffer;
use arrow::datatypes::{DataType, Field, Fields};
use arrow::error::ArrowError;
use arrow::record_batch::RecordBatch;
use tempfile::TempDir;

use super::localization_fixture::{
    ACETYL, Outcome, PHOSPHO, PROTEIN, PROTEIN_SEQUENCE, Psm, candidate, psm, psms_batch, site,
    unread_features, write_batch, write_fasta,
};
use crate::localization::{ModificationTargets, ProteinEnds, read_localized_sites};
use crate::sdrf::SdrfRawTable;

const PYRO_GLU: &str = "UNIMOD:28";

/// One `modifications` entry: accession and positions.
type Modification = (&'static str, &'static [i32]);

/// The searches of an SDRF with one row per data file and its modification
/// parameters.
fn run_targets(
    runs: &[(&str, &[&str])],
) -> Result<ModificationTargets, Box<dyn std::error::Error>> {
    let width = runs
        .iter()
        .map(|(_, parameters)| parameters.len())
        .max()
        .unwrap_or(0);
    let mut text = std::iter::once("comment[data file]")
        .chain(std::iter::repeat_n(
            "comment[modification parameters]",
            width,
        ))
        .collect::<Vec<_>>()
        .join("\t");
    text.push('\n');
    for (data_file, parameters) in runs {
        let mut cells = vec![*data_file];
        cells.extend(parameters.iter().copied());
        cells.resize(width + 1, "");
        text.push_str(&cells.join("\t"));
        text.push('\n');
    }
    let sdrf = SdrfRawTable::from_reader(text.as_bytes())?;
    Ok(ModificationTargets::from_sdrf(
        &sdrf,
        &[PHOSPHO.to_owned(), ACETYL.to_owned(), PYRO_GLU.to_owned()],
    ))
}

/// The searches of the fixture PSMs' only data file, `run-a.raw`.
fn targets(parameters: &[&str]) -> Result<ModificationTargets, Box<dyn std::error::Error>> {
    run_targets(&[("run-a.raw", parameters)])
}

fn modifications_column(rows: &[&[Modification]]) -> Result<ArrayRef, ArrowError> {
    let entries = rows.iter().flat_map(|row| row.iter()).collect::<Vec<_>>();
    let sites = StructArray::try_new(
        Fields::from(vec![Field::new("position", DataType::Int32, false)]),
        vec![Arc::new(Int32Array::from_iter_values(
            entries
                .iter()
                .flat_map(|(_, positions)| positions.iter().copied()),
        )) as ArrayRef],
        None,
    )?;
    let positions = ListArray::try_new(
        Arc::new(Field::new("element", sites.data_type().clone(), true)),
        OffsetBuffer::from_lengths(entries.iter().map(|(_, positions)| positions.len())),
        Arc::new(sites),
        None,
    )?;
    let modifications = StructArray::try_new(
        Fields::from(vec![
            Field::new("accession", DataType::Utf8, true),
            Field::new("positions", positions.data_type().clone(), true),
        ]),
        vec![
            Arc::new(StringArray::from_iter_values(
                entries.iter().map(|(accession, _)| *accession),
            )),
            Arc::new(positions),
        ],
        None,
    )?;
    Ok(Arc::new(ListArray::try_new(
        Arc::new(Field::new(
            "element",
            modifications.data_type().clone(),
            true,
        )),
        OffsetBuffer::from_lengths(rows.iter().map(|row| row.len())),
        Arc::new(modifications),
        None,
    )?))
}

/// Writes the PSMs with a `modifications` column, one entry list per PSM.
fn write_with_modifications(
    directory: &Path,
    psms: &[Psm],
    modifications: &[&[Modification]],
) -> Result<PathBuf, Box<dyn std::error::Error>> {
    let batch = psms_batch(psms)?;
    let schema = batch.schema();
    let columns = schema
        .fields()
        .iter()
        .zip(batch.columns())
        .map(|(field, column)| (field.name().as_str(), Arc::clone(column)))
        .chain([("modifications", modifications_column(modifications)?)]);
    write_batch(
        directory,
        "run-a.psm.parquet",
        &RecordBatch::try_from_iter(columns)?,
    )
}

fn localize_phospho(
    directory: &Path,
    file: PathBuf,
    targets: &ModificationTargets,
) -> Result<Outcome, Box<dyn std::error::Error>> {
    localize_on(directory, file, targets, PHOSPHO, PROTEIN_SEQUENCE)
}

/// Localizes `modification` on an anchor protein with the given sequence.
fn localize_on(
    directory: &Path,
    file: PathBuf,
    targets: &ModificationTargets,
    modification: &str,
    protein_sequence: &str,
) -> Result<Outcome, Box<dyn std::error::Error>> {
    let fasta = write_fasta(directory, &[(PROTEIN, protein_sequence)])?;
    Ok(read_localized_sites(
        &[file],
        &fasta,
        &unread_features(directory),
        &[modification.to_owned()],
        targets,
        0.01,
        0.75,
    )?)
}

/// Localizes acetyl listed on the K of SGEAAVK, which the PSM lists at position 7,
/// on an anchor protein with the given sequence.
fn localize_acetyl_k(
    parameters: &[&str],
    protein_sequence: &str,
) -> Result<Outcome, Box<dyn std::error::Error>> {
    let directory = TempDir::new()?;
    let file = write_with_modifications(
        directory.path(),
        &[psm(1, "SGEAAVK", PROTEIN, None)],
        &[&[(ACETYL, &[7])]],
    )?;
    localize_on(
        directory.path(),
        file,
        &targets(parameters)?,
        ACETYL,
        protein_sequence,
    )
}

const ACETYL_K: &str = "NT=Acetyl;AC=UNIMOD:1;PP=Anywhere;TA=K";
const ACETYL_PROTEIN_N: &str = "NT=Acetyl;AC=UNIMOD:1;PP=Protein N-term";
const ACETYL_PROTEIN_C: &str = "NT=Acetyl;AC=UNIMOD:1;PP=Protein C-term";

#[test]
fn sdrf_parameters_give_the_possible_positions() -> Result<(), Box<dyn std::error::Error>> {
    let targets = targets(&[
        "NT=Phospho;AC=Unimod:21;MT=variable;PP=Anywhere;TA=S,T,Y",
        "NT=Acetyl;AC=UNIMOD:1;MT=variable;PP=Protein N-term",
        "NT=Acetyl;AC=UNIMOD:1;MT=variable;PP=Anywhere;TA=K",
        "NT=Gln->pyro-Glu;AC=UNIMOD:28;MT=variable;PP=Any N-term;TA=Q",
        "NT=Oxidation;AC=UNIMOD:35;MT=variable;PP=Anywhere;TA=M",
    ])?;
    let run = targets.run("run-a").ok_or("run-a is a data file")?;
    let inside = ProteinEnds::default();
    let starts = ProteinEnds { n: true, c: false };
    assert_eq!(
        run.positions(PHOSPHO, "SPTPDGSYR", inside),
        BTreeSet::from([1, 3, 7, 8])
    );
    // Protein N-term applies only to a peptide that starts the protein.
    assert_eq!(
        run.positions(ACETYL, "AKPEK", inside),
        BTreeSet::from([2, 5])
    );
    assert_eq!(
        run.positions(ACETYL, "AKPEK", starts),
        BTreeSet::from([0, 2, 5])
    );
    assert!(run.needs_protein_ends(ACETYL));
    assert!(!run.needs_protein_ends(PHOSPHO));
    // Any N-term applies to every peptide.
    assert_eq!(
        run.positions(PYRO_GLU, "QPEQK", inside),
        BTreeSet::from([1])
    );
    assert!(run.positions(PYRO_GLU, "EPEQK", inside).is_empty());
    // Not requested.
    assert!(run.positions("UNIMOD:35", "MPEMK", inside).is_empty());
    assert!(targets.run("run-b").is_none());
    Ok(())
}

#[test]
fn single_searched_position_is_placed_without_candidates() -> Result<(), Box<dyn std::error::Error>>
{
    let directory = TempDir::new()?;
    let file = write_with_modifications(
        directory.path(),
        &[
            // S6 is the only S, T or Y of SGEAAVK.
            psm(1, "SGEAAVK", PROTEIN, None),
            // TPSYEK has three.
            psm(2, "TPSYEK", PROTEIN, None),
            // Candidates cover the phospho; `modifications` is not read for it.
            psm(
                3,
                "TPSYEK",
                PROTEIN,
                Some(vec![
                    candidate(1, "T", PHOSPHO, false, Some(0.001)),
                    candidate(3, "S", PHOSPHO, true, Some(0.001)),
                ]),
            ),
            Psm {
                is_decoy: true,
                ..psm(4, "SGEAAVK", PROTEIN, None)
            },
            psm(5, "SGEAAVK", PROTEIN, None),
        ],
        &[
            &[(PHOSPHO, &[1])],
            &[(PHOSPHO, &[3])],
            &[(PHOSPHO, &[1])],
            &[(PHOSPHO, &[1])],
            &[(ACETYL, &[0])],
        ],
    )?;
    let targets = targets(&["NT=Phospho;AC=UNIMOD:21;PP=Anywhere;TA=S,T,Y"])?;
    let (sites, counts) = localize_phospho(directory.path(), file, &targets)?;
    assert_eq!(
        sites,
        vec![site(1, 'S', 6, PHOSPHO, 1), site(3, 'S', 16, PHOSPHO, 1)]
    );
    assert_eq!(counts.not_localized, 1);
    assert_eq!(counts.decoys, 1);
    Ok(())
}

#[test]
fn modification_absent_from_the_sdrf_is_not_placed() -> Result<(), Box<dyn std::error::Error>> {
    let directory = TempDir::new()?;
    let file = write_with_modifications(
        directory.path(),
        &[psm(1, "SGEAAVK", PROTEIN, None)],
        &[&[(PHOSPHO, &[1])]],
    )?;
    let targets = targets(&["NT=Oxidation;AC=UNIMOD:35;PP=Anywhere;TA=M"])?;
    let (sites, counts) = localize_phospho(directory.path(), file, &targets)?;
    assert!(sites.is_empty(), "{sites:?}");
    assert_eq!(counts.not_localized, 1);
    Ok(())
}

#[test]
fn listed_positions_must_be_the_searched_ones() -> Result<(), Box<dyn std::error::Error>> {
    let directory = TempDir::new()?;
    let file = write_with_modifications(
        directory.path(),
        &[
            // S6 and T14 are the only S or T of SGEAAVKRT.
            psm(1, "SGEAAVKRT", PROTEIN, None),
            // T14 and S16 are the searched residues of TPSYEK, but Y17 is listed too.
            psm(2, "TPSYEK", PROTEIN, None),
        ],
        &[&[(PHOSPHO, &[1, 9])], &[(PHOSPHO, &[1, 3, 4])]],
    )?;
    let targets = targets(&["NT=Phospho;AC=UNIMOD:21;PP=Anywhere;TA=S,T"])?;
    let (sites, counts) = localize_phospho(directory.path(), file, &targets)?;
    assert_eq!(
        sites,
        vec![site(1, 'S', 6, PHOSPHO, 2), site(1, 'T', 14, PHOSPHO, 2)]
    );
    assert_eq!(counts.not_localized, 1);
    Ok(())
}

#[test]
fn protein_n_term_search_does_not_reach_an_internal_peptide()
-> Result<(), Box<dyn std::error::Error>> {
    // SGEAAVK sits inside the protein, so its K is the only searched position.
    let (sites, counts) = localize_acetyl_k(&[ACETYL_K, ACETYL_PROTEIN_N], PROTEIN_SEQUENCE)?;
    assert_eq!(sites, vec![site(1, 'K', 12, ACETYL, 1)]);
    assert_eq!(counts.not_localized, 0);
    Ok(())
}

#[test]
fn protein_n_term_search_reaches_a_peptide_after_the_initiator_methionine()
-> Result<(), Box<dyn std::error::Error>> {
    // After the initiator M, SGEAAVK starts the protein: its N-terminus could carry the
    // acetyl too.
    let (sites, counts) = localize_acetyl_k(&[ACETYL_K, ACETYL_PROTEIN_N], "MSGEAAVKRL")?;
    assert!(sites.is_empty(), "{sites:?}");
    assert_eq!(counts.not_localized, 1);
    // Without a leading M, a peptide from the second residue is internal.
    let (sites, _) = localize_acetyl_k(&[ACETYL_K, ACETYL_PROTEIN_N], "ASGEAAVKRL")?;
    assert_eq!(sites, vec![site(1, 'K', 8, ACETYL, 1)]);
    Ok(())
}

#[test]
fn protein_c_term_search_reaches_only_the_last_peptide() -> Result<(), Box<dyn std::error::Error>> {
    let (sites, counts) = localize_acetyl_k(&[ACETYL_K, ACETYL_PROTEIN_C], "MKAASGEAAVK")?;
    assert!(sites.is_empty(), "{sites:?}");
    assert_eq!(counts.not_localized, 1);
    let (sites, _) = localize_acetyl_k(&[ACETYL_K, ACETYL_PROTEIN_C], "MKAASGEAAVKR")?;
    assert_eq!(sites, vec![site(1, 'K', 11, ACETYL, 1)]);
    Ok(())
}

#[test]
fn occurrences_allowing_different_positions_leave_the_modification_unplaced()
-> Result<(), Box<dyn std::error::Error>> {
    // SGEAAVK both starts the protein and recurs inside it.
    let (sites, counts) = localize_acetyl_k(&[ACETYL_K, ACETYL_PROTEIN_N], "SGEAAVKRSGEAAVKL")?;
    assert!(sites.is_empty(), "{sites:?}");
    assert_eq!(counts.not_localized, 1);
    Ok(())
}

#[test]
fn each_run_uses_its_own_search() -> Result<(), Box<dyn std::error::Error>> {
    let directory = TempDir::new()?;
    let file = write_with_modifications(
        directory.path(),
        &[psm(1, "SGEAAVK", PROTEIN, None)],
        &[&[(ACETYL, &[7])]],
    )?;
    // Another data file also searched acetyl on S; the PSMs' run-a did not.
    let targets = run_targets(&[
        ("run-a.raw", &[ACETYL_K]),
        (
            "run-b.raw",
            &[ACETYL_K, "NT=Acetyl;AC=UNIMOD:1;PP=Anywhere;TA=S"],
        ),
    ])?;
    let (sites, _) = localize_on(directory.path(), file, &targets, ACETYL, PROTEIN_SEQUENCE)?;
    assert_eq!(sites, vec![site(1, 'K', 12, ACETYL, 1)]);
    Ok(())
}

#[test]
fn run_missing_from_the_sdrf_leaves_the_modification_unplaced()
-> Result<(), Box<dyn std::error::Error>> {
    let directory = TempDir::new()?;
    let file = write_with_modifications(
        directory.path(),
        &[psm(1, "SGEAAVK", PROTEIN, None)],
        &[&[(ACETYL, &[7])]],
    )?;
    let targets = run_targets(&[("run-b.raw", &[ACETYL_K])])?;
    let (sites, counts) = localize_on(directory.path(), file, &targets, ACETYL, PROTEIN_SEQUENCE)?;
    assert!(sites.is_empty(), "{sites:?}");
    assert_eq!((counts.not_localized, counts.unknown_run), (1, 1));
    Ok(())
}

#[test]
fn an_assay_name_finds_the_searches_of_its_data_file() -> Result<(), Box<dyn std::error::Error>> {
    let text = concat!(
        "assay name\tcomment[data file]\tcomment[modification parameters]\n",
        "run 1\tplex-a.raw\tNT=Acetyl;AC=UNIMOD:1;PP=Protein N-term\n",
        "run 2\tplex-b.raw\tNT=Acetyl;AC=UNIMOD:1;PP=Anywhere;TA=K\n",
    );
    let sdrf = SdrfRawTable::from_reader(text.as_bytes())?;
    let targets = ModificationTargets::from_sdrf(&sdrf, &[ACETYL.to_owned()]);
    for (name, protein_end) in [("run 1", true), ("plex-a", true), ("run 2", false)] {
        let run = targets.run(name).ok_or(name)?;
        assert_eq!(run.needs_protein_ends(ACETYL), protein_end, "{name}");
    }
    assert!(targets.run("run 3").is_none());
    Ok(())
}
