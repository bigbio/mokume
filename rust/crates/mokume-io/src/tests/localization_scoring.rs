use super::localization_fixture::{
    ACETYL, Candidate, GG, PHOSPHO, PROTEIN, Scores, candidate, localize, psm, site,
};

const NAN: f64 = f64::NAN;

fn scored(candidate: Candidate, site_score: f64) -> Candidate {
    Candidate {
        site_score: Some(site_score),
        ..candidate
    }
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
fn high_flr_on_unassigned_candidate_drops_the_psm() -> Result<(), Box<dyn std::error::Error>> {
    let psms = [psm(
        1,
        "TPSYEK",
        PROTEIN,
        Some(vec![
            scored(candidate(3, "S", PHOSPHO, true, Some(0.005)), 2.0),
            scored(candidate(1, "T", PHOSPHO, false, Some(0.2)), 1.0),
        ]),
    )];
    let (sites, counts) = localize(&psms, &[PHOSPHO])?;
    assert!(sites.is_empty(), "{sites:?}");
    assert_eq!(counts.not_localized, 1);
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
