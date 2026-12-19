//! Anchor proteins and feature links taken from the QPX feature parquet, for PSM
//! files without `anchor_protein` or `feature_id`.

use tempfile::TempDir;

use super::localization_fixture::{
    Feature, Outcome, PHOSPHO, PROTEIN, PROTEIN_SEQUENCE, Psm, candidate, psm, psms_batch, site,
    write_batch, write_fasta, write_features,
};
use crate::localization::{ModificationTargets, read_localized_sites};

/// A PSM of feature `feature_id` with the phospho on peptide residue 1, S6 of the protein.
fn phospho_s6(feature_id: i64) -> Psm {
    psm(
        feature_id,
        "SGEAAVK",
        PROTEIN,
        Some(vec![candidate(1, "S", PHOSPHO, true, None)]),
    )
}

/// Localizes PSMs written without the `dropped` columns against a feature parquet.
fn localize_with_features(
    psms: &[Psm],
    dropped: &[&str],
    features: &[Feature],
    with_psm_ids: bool,
) -> Result<Outcome, Box<dyn std::error::Error>> {
    let directory = TempDir::new()?;
    let mut batch = psms_batch(psms)?;
    for column in dropped {
        batch.remove_column(batch.schema().index_of(column)?);
    }
    let file = write_batch(directory.path(), "run-a.psm.parquet", &batch)?;
    let fasta = write_fasta(directory.path(), &[(PROTEIN, PROTEIN_SEQUENCE)])?;
    let features = write_features(directory.path(), features, with_psm_ids)?;
    Ok(read_localized_sites(
        &[file],
        &fasta,
        &features,
        &[PHOSPHO.to_owned()],
        &ModificationTargets::default(),
        0.01,
        0.75,
    )?)
}

#[test]
fn anchor_comes_from_the_feature_when_psms_have_none() -> Result<(), Box<dyn std::error::Error>> {
    let (sites, counts) = localize_with_features(
        &[phospho_s6(1), phospho_s6(2), phospho_s6(3)],
        &["anchor_protein"],
        // Feature 2 has no anchor protein and feature 3 is not in the parquet.
        &[(1, Some("P00001"), None), (2, None, None)],
        false,
    )?;
    assert_eq!(sites, vec![site(1, 'S', 6, PHOSPHO, 1)]);
    assert_eq!(counts.no_anchor, 2);
    assert_eq!(counts.protein_missing, 0);
    Ok(())
}

#[test]
fn own_anchor_comes_before_the_feature_anchor() -> Result<(), Box<dyn std::error::Error>> {
    let (sites, counts) = localize_with_features(
        &[
            phospho_s6(1),
            Psm {
                anchor_protein: None,
                ..phospho_s6(2)
            },
        ],
        &[],
        // P00009 is not in the FASTA: taking it for feature 1 would lose the PSM.
        &[(1, Some("P00009"), None), (2, Some("P00001"), None)],
        false,
    )?;
    assert_eq!(
        sites,
        vec![site(1, 'S', 6, PHOSPHO, 1), site(2, 'S', 6, PHOSPHO, 1)]
    );
    assert_eq!(counts.protein_missing, 0);
    assert_eq!(counts.no_anchor, 0);
    Ok(())
}

#[test]
fn psm_ids_link_psms_with_a_null_feature_id() -> Result<(), Box<dyn std::error::Error>> {
    let (sites, counts) = localize_with_features(
        // psm_id is the row number: PSM 2 is listed by feature 20, PSM 3 by none.
        &[
            phospho_s6(10),
            Psm {
                feature_id: None,
                ..phospho_s6(0)
            },
            Psm {
                feature_id: None,
                ..phospho_s6(0)
            },
        ],
        &["anchor_protein"],
        &[
            (10, Some("P00001"), Some(vec![1])),
            (20, Some("P00001"), Some(vec![2])),
        ],
        true,
    )?;
    assert_eq!(
        sites,
        vec![site(10, 'S', 6, PHOSPHO, 1), site(20, 'S', 6, PHOSPHO, 1)]
    );
    assert_eq!(counts.no_feature, 1);
    Ok(())
}

#[test]
fn psm_ids_link_psms_without_a_feature_id_column() -> Result<(), Box<dyn std::error::Error>> {
    let (sites, counts) = localize_with_features(
        &[phospho_s6(0), phospho_s6(0)],
        &["feature_id", "anchor_protein"],
        &[(30, Some("P00001"), Some(vec![2, 1]))],
        true,
    )?;
    assert_eq!(
        sites,
        vec![site(30, 'S', 6, PHOSPHO, 1), site(30, 'S', 6, PHOSPHO, 1)]
    );
    assert_eq!(counts.no_feature, 0);
    Ok(())
}

#[test]
fn no_feature_id_and_no_psm_ids_is_an_error() -> Result<(), Box<dyn std::error::Error>> {
    // Without the column, and with the column empty as OpenMS writes it.
    for (psm_ids, with_psm_ids) in [(None, false), (None, true), (Some(vec![]), true)] {
        let message = match localize_with_features(
            &[phospho_s6(0)],
            &["feature_id"],
            &[(1, Some("P00001"), psm_ids)],
            with_psm_ids,
        ) {
            Ok(_) => return Err("PSMs that nothing links to features must be an error".into()),
            Err(error) => error.to_string(),
        };
        assert!(message.contains("lists no `psm_ids`"), "{message}");
    }
    Ok(())
}
