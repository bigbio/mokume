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
use crate::localization::{ModificationTargets, read_localized_sites};
use crate::sdrf::SdrfRawTable;

const PYRO_GLU: &str = "UNIMOD:28";

/// One `modifications` entry: accession and positions.
type Modification = (&'static str, &'static [i32]);

fn targets(parameters: &[&str]) -> Result<ModificationTargets, Box<dyn std::error::Error>> {
    let header = vec!["comment[modification parameters]"; parameters.len()].join("\t");
    let sdrf =
        SdrfRawTable::from_reader(format!("{header}\n{}\n", parameters.join("\t")).as_bytes())?;
    Ok(ModificationTargets::from_sdrf(
        &sdrf,
        &[PHOSPHO.to_owned(), ACETYL.to_owned(), PYRO_GLU.to_owned()],
    ))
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
    let fasta = write_fasta(directory, &[(PROTEIN, PROTEIN_SEQUENCE)])?;
    Ok(read_localized_sites(
        &[file],
        &fasta,
        &unread_features(directory),
        &[PHOSPHO.to_owned()],
        targets,
        0.01,
        0.75,
    )?)
}

#[test]
fn sdrf_parameters_give_the_possible_positions() -> Result<(), Box<dyn std::error::Error>> {
    let targets = targets(&[
        "NT=Phospho;AC=Unimod:21;MT=variable;PP=Anywhere;TA=S,T,Y",
        "NT=Acetyl;AC=UNIMOD:1;MT=variable;PP=Protein N-term",
        "NT=Acetyl;AC=UNIMOD:1;MT=variable;PP=Anywhere;TA=K",
        "NT=Gln->pyro-Glu;AC=UNIMOD:28;MT=variable;PP=Any N-term;TA=Q",
        "NT=Oxidation;AC=UNIMOD:35;MT=variable;PP=Anywhere;TA=M",
    ])?;
    assert_eq!(
        targets.positions(PHOSPHO, "SPTPDGSYR"),
        BTreeSet::from([1, 3, 7, 8])
    );
    assert_eq!(
        targets.positions(ACETYL, "AKPEK"),
        BTreeSet::from([0, 2, 5])
    );
    assert_eq!(targets.positions(PYRO_GLU, "QPEQK"), BTreeSet::from([1]));
    assert!(targets.positions(PYRO_GLU, "EPEQK").is_empty());
    // Not requested.
    assert!(targets.positions("UNIMOD:35", "MPEMK").is_empty());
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
