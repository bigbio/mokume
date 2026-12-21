//! Placing a modification that a PSM lists but no candidate covers, from the
//! SDRF modification parameters of the PSM's data file.

use std::collections::BTreeSet;

use mokume_core::Result;

use super::candidates::{Candidate, read_modifications};
use super::fasta::merge_isoleucine;
use super::targets::{ProteinEnds, RunTargets};
use super::{PsmColumns, SiteReader};

impl SiteReader<'_> {
    /// Adds as assigned candidates the positions of each requested modification that
    /// the PSM's `modifications` lists but no candidate covers, when they are exactly
    /// the positions the SDRF allows on the peptide in the PSM's data file; returns
    /// whether a modification was left unplaced because they differ or cannot be told.
    pub(super) fn add_uncovered(
        &mut self,
        columns: &PsmColumns<'_>,
        row: usize,
        candidates: &mut Vec<Candidate>,
    ) -> Result<bool> {
        let uncovered = self.uncovered(columns, row, candidates)?;
        if uncovered.is_empty() {
            return Ok(false);
        }
        let all_targets = self.targets;
        let Some(targets) = columns.run(row)?.and_then(|run| all_targets.run(&run)) else {
            self.counts.unknown_run += 1;
            return Ok(true);
        };
        let sequence = columns.sequence(row)?;
        let mut unplaced = false;
        for (accession, positions) in uncovered {
            let allowed = if targets.needs_protein_ends(&accession) {
                self.positions_on_anchor(columns, row, &sequence, targets, &accession)?
            } else {
                Some(targets.positions(&accession, &sequence, ProteinEnds::default()))
            };
            if allowed != Some(positions.iter().copied().collect::<BTreeSet<_>>()) {
                unplaced = true;
                continue;
            }
            candidates.extend(positions.into_iter().map(|position| Candidate {
                position,
                accession: Some(accession.clone()),
                assigned: true,
                probability: None,
                local_flr: None,
                site_score: None,
            }));
        }
        Ok(unplaced)
    }

    /// The requested modifications the PSM lists with positions but no candidate
    /// covers; each is marked as seen.
    fn uncovered(
        &mut self,
        columns: &PsmColumns<'_>,
        row: usize,
        candidates: &[Candidate],
    ) -> Result<Vec<(String, Vec<i32>)>> {
        let Some(column) = columns.modifications else {
            return Ok(Vec::new());
        };
        let uncovered = read_modifications(column, row)?
            .into_iter()
            .filter(|(accession, positions)| {
                !positions.is_empty()
                    && self.is_requested(accession)
                    && !candidates
                        .iter()
                        .any(|candidate| candidate.accession.as_deref() == Some(accession.as_str()))
            })
            .collect::<Vec<_>>();
        for (accession, _) in &uncovered {
            self.seen.insert(accession.clone());
        }
        Ok(uncovered)
    }

    /// The positions `targets` allow `modification` on the peptide given where it sits
    /// in the PSM's anchor protein; `None` when the anchor protein or the peptide in
    /// it is not found, or when its occurrences allow different positions.
    fn positions_on_anchor(
        &mut self,
        columns: &PsmColumns<'_>,
        row: usize,
        sequence: &str,
        targets: RunTargets<'_>,
        modification: &str,
    ) -> Result<Option<BTreeSet<i32>>> {
        let Some(feature_id) = self.feature_of(columns, row)? else {
            return Ok(None);
        };
        let Some(anchor) = self.anchor_of(columns, row, feature_id)? else {
            return Ok(None);
        };
        let peptide = merge_isoleucine(sequence);
        Ok(self
            .proteins
            .get(anchor.trim())
            .filter(|_| !peptide.is_empty())
            .and_then(|protein| {
                positions_in_protein(&protein.merged, &peptide, |ends| {
                    targets.positions(modification, sequence, ends)
                })
            }))
    }
}

/// The positions `allowed` gives at every occurrence of `peptide` in the merged
/// protein sequence `merged`; `None` when the peptide is absent or when its
/// occurrences allow different positions. An occurrence at the first residue, or
/// at the second after an initiator methionine, starts the protein.
fn positions_in_protein(
    merged: &str,
    peptide: &str,
    allowed: impl Fn(ProteinEnds) -> BTreeSet<i32>,
) -> Option<BTreeSet<i32>> {
    let mut positions = None;
    let mut next = merged.find(peptide);
    while let Some(start) = next {
        let here = allowed(ProteinEnds {
            n: start == 0 || (start == 1 && merged.starts_with('M')),
            c: start + peptide.len() == merged.len(),
        });
        if positions.as_ref().is_some_and(|previous| *previous != here) {
            return None;
        }
        positions = Some(here);
        next = merged
            .get(start + 1..)
            .and_then(|rest| rest.find(peptide))
            .map(|offset| start + 1 + offset);
    }
    positions
}
