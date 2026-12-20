//! The site probability cut for candidates without LucXor scores (e.g. andes IPF).

use tempfile::TempDir;

use super::localization_fixture::{
    Candidate, PHOSPHO, PROTEIN, PROTEIN_SEQUENCE, candidate, localize, psm, site, unread_features,
    write_fasta, write_psms,
};
use crate::localization::{ModificationTargets, read_localized_sites};

fn with_probability(candidate: Candidate, probability: f64) -> Candidate {
    Candidate {
        probability: Some(probability),
        ..candidate
    }
}

/// A phospho candidate on peptide residue `position` without LucXor scores.
fn phospho(position: i32, amino_acid: &'static str, assigned: bool, probability: f64) -> Candidate {
    with_probability(
        candidate(position, amino_acid, PHOSPHO, assigned, None),
        probability,
    )
}

#[test]
fn most_probable_candidates_are_placed() -> Result<(), Box<dyn std::error::Error>> {
    let (sites, counts) = localize(
        &[
            // TPSYEK starts at T14. The search placed the phospho on T14; IPF puts it on S16.
            psm(
                1,
                "TPSYEK",
                PROTEIN,
                Some(vec![
                    phospho(1, "T", true, 0.1),
                    phospho(3, "S", false, 0.9),
                ]),
            ),
            // The best placement is below the cut.
            psm(
                2,
                "TPSYEK",
                PROTEIN,
                Some(vec![
                    phospho(1, "T", true, 0.4),
                    phospho(3, "S", false, 0.6),
                ]),
            ),
            // Two sites over three candidates: T14 and S16 are placed, Y17 is not.
            psm(
                3,
                "TPSYEK",
                PROTEIN,
                Some(vec![
                    phospho(1, "T", true, 0.95),
                    phospho(3, "S", false, 0.9),
                    phospho(4, "Y", true, 0.15),
                ]),
            ),
        ],
        &[PHOSPHO],
    )?;
    assert_eq!(
        sites,
        vec![
            site(1, 'S', 16, PHOSPHO, 1),
            site(3, 'T', 14, PHOSPHO, 2),
            site(3, 'S', 16, PHOSPHO, 2),
        ]
    );
    assert_eq!(counts.not_localized, 1);
    Ok(())
}

#[test]
fn single_listed_placement_is_cut() -> Result<(), Box<dyn std::error::Error>> {
    // A producer may leave out unlikely candidates, so a lone candidate is not certain.
    let (sites, counts) = localize(
        &[
            psm(
                1,
                "SGEAAVK",
                PROTEIN,
                Some(vec![phospho(1, "S", true, 0.9)]),
            ),
            psm(
                2,
                "SGEAAVK",
                PROTEIN,
                Some(vec![phospho(1, "S", true, 0.5)]),
            ),
        ],
        &[PHOSPHO],
    )?;
    assert_eq!(sites, vec![site(1, 'S', 6, PHOSPHO, 1)]);
    assert_eq!(counts.not_localized, 1);
    Ok(())
}

/// A phospho candidate the producer placed without localizing it.
fn unlocalized(position: i32, amino_acid: &'static str) -> Candidate {
    candidate(position, amino_acid, PHOSPHO, true, None)
}

#[test]
fn placed_site_without_probability_fails() -> Result<(), Box<dyn std::error::Error>> {
    let directory = TempDir::new()?;
    let file = write_psms(
        directory.path(),
        "run-a.psm.parquet",
        &[
            // As many candidates as sites, but T14 was not localized.
            psm(
                1,
                "TPSYEK",
                PROTEIN,
                Some(vec![unlocalized(1, "T"), phospho(3, "S", true, 0.99)]),
            ),
            // Sorting by probability alone would move the T14 phospho to Y17 at a cut of 0.5.
            psm(
                2,
                "TPSYEK",
                PROTEIN,
                Some(vec![
                    unlocalized(1, "T"),
                    phospho(3, "S", true, 0.5),
                    phospho(4, "Y", false, 0.5),
                ]),
            ),
        ],
    )?;
    let fasta = write_fasta(directory.path(), &[(PROTEIN, PROTEIN_SEQUENCE)])?;
    let (sites, counts) = read_localized_sites(
        &[file],
        &fasta,
        &unread_features(directory.path()),
        &[PHOSPHO.to_owned()],
        &ModificationTargets::default(),
        0.01,
        0.5,
    )?;
    assert!(sites.is_empty(), "{sites:?}");
    assert_eq!(counts.not_localized, 2);
    Ok(())
}

#[test]
fn lucxor_scores_take_precedence_over_probability() -> Result<(), Box<dyn std::error::Error>> {
    let (sites, counts) = localize(
        &[
            // The local FLR passes; the probabilities alone would fail.
            psm(
                1,
                "TPSYEK",
                PROTEIN,
                Some(vec![
                    with_probability(candidate(1, "T", PHOSPHO, false, Some(0.005)), 0.5),
                    with_probability(candidate(3, "S", PHOSPHO, true, Some(0.005)), 0.5),
                ]),
            ),
            // The local FLR fails; the probabilities alone would pass.
            psm(
                2,
                "TPSYEK",
                PROTEIN,
                Some(vec![
                    with_probability(candidate(1, "T", PHOSPHO, false, Some(0.2)), 0.01),
                    with_probability(candidate(3, "S", PHOSPHO, true, Some(0.2)), 0.99),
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
fn site_probability_cut_is_a_fraction() -> Result<(), Box<dyn std::error::Error>> {
    let directory = TempDir::new()?;
    let file = write_psms(
        directory.path(),
        "run-a.psm.parquet",
        &[psm(
            1,
            "SGEAAVK",
            PROTEIN,
            Some(vec![phospho(1, "S", true, 1.0)]),
        )],
    )?;
    let fasta = write_fasta(directory.path(), &[(PROTEIN, PROTEIN_SEQUENCE)])?;
    for cut in [-0.1, 1.5, f64::NAN] {
        let message = match read_localized_sites(
            std::slice::from_ref(&file),
            &fasta,
            &unread_features(directory.path()),
            &[PHOSPHO.to_owned()],
            &ModificationTargets::default(),
            0.01,
            cut,
        ) {
            Ok(_) => return Err(format!("site probability cut {cut} must be an error").into()),
            Err(error) => error.to_string(),
        };
        assert!(message.contains("minimum site probability"), "{message}");
    }
    Ok(())
}
