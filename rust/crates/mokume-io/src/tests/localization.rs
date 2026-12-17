use tempfile::TempDir;

use super::localization_fixture::{
    PHOSPHO, PROTEIN, PROTEIN_SEQUENCE, Psm, candidate, localize, psm, psms_batch, site,
    write_batch, write_fasta, write_psms,
};
use crate::localization::{LocalizedSite, read_localized_sites};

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
fn bare_accession_anchors_are_found() -> Result<(), Box<dyn std::error::Error>> {
    let (sites, counts) = localize(
        &[
            // QPX writes anchors as bare accessions.
            psm(
                1,
                "SGEAAVK",
                "P00001",
                Some(vec![candidate(1, "S", PHOSPHO, true, None)]),
            ),
            psm(
                2,
                "SGEAAVK",
                "P99999",
                Some(vec![candidate(1, "S", PHOSPHO, true, None)]),
            ),
        ],
        &[PHOSPHO],
    )?;
    assert_eq!(sites, vec![site(1, 'S', 6, PHOSPHO, 1)]);
    assert_eq!(counts.protein_missing, 1);
    Ok(())
}

#[test]
fn shared_accessions_are_not_guessed() -> Result<(), Box<dyn std::error::Error>> {
    let directory = TempDir::new()?;
    let file = write_psms(
        directory.path(),
        "run-a.psm.parquet",
        &[
            psm(
                1,
                "SGEAAVK",
                "P00005",
                Some(vec![candidate(1, "S", PHOSPHO, true, None)]),
            ),
            psm(
                2,
                "SGEAAVK",
                "CONTAM_P00006",
                Some(vec![candidate(1, "S", PHOSPHO, true, None)]),
            ),
        ],
    )?;
    // Two entries share the accession P00005; the contaminant repeats its prefix.
    let fasta = write_fasta(
        directory.path(),
        &[
            ("sp|P00005|A", "MSGEAAVKR"),
            ("tr|P00005|B", "MKSGEAAVKR"),
            ("CONTAM_sp|CONTAM_P00006|C", "MSGEAAVKR"),
        ],
    )?;
    let (sites, counts) = read_localized_sites(&[file], &fasta, &[PHOSPHO.to_owned()], 0.01)?;
    assert_eq!(
        sites,
        vec![LocalizedSite {
            protein: "CONTAM_P00006".to_owned(),
            ..site(2, 'S', 2, PHOSPHO, 1)
        }]
    );
    assert_eq!(counts.protein_missing, 1);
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
                "CON_P00003",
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

fn conflicting_psms() -> [Psm; 6] {
    [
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
    ]
}

#[test]
fn conflicting_localizations_are_counted() -> Result<(), Box<dyn std::error::Error>> {
    let (sites, counts) = localize(&conflicting_psms(), &[PHOSPHO])?;
    assert_eq!(counts.conflicting_features, 1);
    assert!(sites.contains(&site(1, 'S', 16, PHOSPHO, 1)));
    assert!(sites.contains(&site(1, 'T', 14, PHOSPHO, 1)));
    Ok(())
}

#[test]
fn one_position_on_two_proteins_is_a_conflict() -> Result<(), Box<dyn std::error::Error>> {
    let directory = TempDir::new()?;
    // Two PSMs of feature 1 anchor SGEAAVK to different proteins, both at S6.
    let file = write_psms(
        directory.path(),
        "run-a.psm.parquet",
        &[
            psm(
                1,
                "SGEAAVK",
                PROTEIN,
                Some(vec![candidate(1, "S", PHOSPHO, true, None)]),
            ),
            psm(
                1,
                "SGEAAVK",
                "sp|P00002|OTHER_HUMAN",
                Some(vec![candidate(1, "S", PHOSPHO, true, None)]),
            ),
        ],
    )?;
    let fasta = write_fasta(
        directory.path(),
        &[
            (PROTEIN, PROTEIN_SEQUENCE),
            ("sp|P00002|OTHER_HUMAN", "MKAAASGEAAVKR"),
        ],
    )?;
    let (sites, counts) = read_localized_sites(&[file], &fasta, &[PHOSPHO.to_owned()], 0.01)?;
    assert_eq!(sites.len(), 2);
    assert_eq!(counts.conflicting_features, 1);
    Ok(())
}
