//! Site localizations from QPX PSM files, placed on protein positions.
//!
//! Each localization file is a QPX PSM parquet whose `modification_candidates`
//! list holds the possible placements of every modification on the peptide.
//! A candidate marked `assigned` is the search engine's placement. When more than
//! one placement was possible, LucXor scores every candidate (site score) and the
//! chosen placement (local false localization rate); its ranking then decides.
//! A modification that a PSM lists in `modifications` but no candidate covers is
//! placed where the PSM puts it only when the SDRF modification parameters leave it
//! no other position on the peptide.

mod batches;
mod candidates;
mod fasta;
mod features;
mod targets;

use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};

use arrow::array::Array;
use arrow::record_batch::RecordBatch;
use mokume_core::{MokumeError, Result};

use crate::psm::{optional_bool, optional_i64};
use crate::qpx::optional_string_value;

use batches::projected_batches;
use candidates::{Candidate, read_candidates, read_modifications};
use fasta::{Fasta, Protein, merge_isoleucine, read_fasta};
use features::FeatureIndex;

pub use targets::ModificationTargets;

/// Score holding the local false localization rate of a candidate placement.
pub const LOCAL_FLR_SCORE: &str = "onsite_lucxor_local_flr";

/// Score ranking the candidate placements of one modification (higher is better).
pub const SITE_SCORE: &str = "onsite_lucxor_site_score";

/// Sites of one modification per PSM above this value share the top multiplicity class ("3+").
pub const MAX_MULTIPLICITY: u8 = 3;

const COLUMNS: &[&str] = &[
    "psm_id",
    "feature_id",
    "sequence",
    "is_decoy",
    "anchor_protein",
    "modification_candidates",
    "modifications",
];

/// One localized modification site carried by one PSM.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalizedSite {
    pub feature_id: i64,
    /// Accession of the anchor protein: `P08237` for `sp|P08237|PFKAM_HUMAN`, with any
    /// prefix kept (`CON_P08237` for `CON_sp|P08237|PFKAM_HUMAN`).
    pub protein: String,
    pub residue: char,
    /// 1-based residue position in the protein sequence.
    pub position: u32,
    /// Modification accession, e.g. `UNIMOD:21`.
    pub modification: String,
    /// Number of kept sites of the same modification on the PSM, capped at [`MAX_MULTIPLICITY`].
    pub multiplicity: u8,
}

/// What happened to the PSMs read from the localization files.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LocalizationCounts {
    /// Every PSM row read, decoys included.
    pub psms: usize,
    /// Decoy PSMs, never localized.
    pub decoys: usize,
    /// Target PSMs carrying a requested modification whose placement failed the local FLR
    /// or site probability cut, or that no candidate covers and that had several possible
    /// positions as searched.
    pub not_localized: usize,
    /// Localized PSMs whose anchor protein is absent from the FASTA or does not contain the peptide.
    pub protein_missing: usize,
    /// Localized PSMs without an anchor protein of their own whose feature has none either
    /// (or is absent from the feature parquet, e.g. removed by the protein FDR).
    pub no_anchor: usize,
    /// Localized PSMs whose peptide occurs more than once in the anchor protein (first occurrence used).
    pub repeated_peptide: usize,
    /// Localized PSMs linked to no feature: no `feature_id` (QPX allows a null one) and in
    /// no feature's `psm_ids`.
    pub no_feature: usize,
    /// Features whose PSMs placed a modification on different residues, so the feature feeds
    /// more sites of that modification than any one of its PSMs carries.
    pub conflicting_features: usize,
}

/// Reads localized sites of the requested modifications from QPX PSM files.
///
/// N, the number of assigned candidates of a requested modification, is the number of
/// its sites. A modification that LucXor scored (any candidate with a site score or
/// local FLR) is placed on its N best candidates by [`SITE_SCORE`] (ties keep assigned
/// candidates first), or on the assigned ones without a site score, and passes when
/// the largest [`LOCAL_FLR_SCORE`] over all its candidates is at most `max_local_flr`;
/// it fails without any FLR. Otherwise, without any candidate `probability`, the
/// modification passes only on a single possible placement (as many candidates as
/// sites). With probabilities, it is placed on its N most probable candidates (ties
/// keep assigned candidates first) and passes when each placed probability is at least
/// `min_site_probability`; it fails when an assigned candidate has no probability, a
/// site the producer did not localize. A producer that localizes may leave out
/// unlikely candidates, so a single listed placement is cut too. A PSM is kept when
/// every requested modification placed on it passes.
///
/// A requested modification that the PSM's `modifications` lists but no candidate
/// covers passes on its listed positions when they are exactly the positions `targets`
/// (the SDRF modification parameters) allow on the peptide, and fails otherwise,
/// including when the SDRF does not list it.
///
/// A kept PSM belongs to the feature of its `feature_id`, or else to the feature of
/// `features` (the QPX feature parquet) whose `psm_ids` list its `psm_id`; without
/// either it is counted in [`LocalizationCounts::no_feature`] and skipped. Its anchor
/// protein is its own `anchor_protein` when it has one, otherwise the
/// `anchor_protein` of its feature; without either it is counted in
/// [`LocalizationCounts::no_anchor`] and skipped. The feature parquet is read only
/// when a PSM needs it. Proteins are looked up by the full first token of the FASTA
/// header or by its accession. Sites are placed on the anchor protein at the first
/// occurrence of the peptide sequence, with I and L treated as equal, and take their
/// residue from the protein sequence. Terminal candidates (position 0, the
/// N-terminus, or past the last residue, the C-terminus) count for the cut
/// but give no site and no multiplicity.
///
/// A requested modification that appears in no candidate and in no `modifications`
/// list of a target PSM of any file is an error, as
/// is a localization file with neither `feature_id` nor `psm_id`, or without
/// `feature_id` when no feature of the parquet lists `psm_ids`.
pub fn read_localized_sites(
    files: &[PathBuf],
    fasta: &Path,
    features: &Path,
    modifications: &[String],
    targets: &ModificationTargets,
    max_local_flr: f64,
    min_site_probability: f64,
) -> Result<(Vec<LocalizedSite>, LocalizationCounts)> {
    if modifications.is_empty() {
        return Err(invalid_input("no modification accession requested"));
    }
    check_cuts(max_local_flr, min_site_probability)?;
    let mut reader = SiteReader {
        proteins: read_fasta(fasta)?,
        features_path: features,
        features: None,
        modifications,
        targets,
        max_local_flr,
        min_site_probability,
        sites: Vec::new(),
        counts: LocalizationCounts::default(),
        seen: HashSet::new(),
        feature_sites: HashMap::new(),
    };
    for file in files {
        reader.read_file(file)?;
    }
    reader.counts.conflicting_features = reader.conflicting_features();
    let absent = modifications
        .iter()
        .filter(|modification| !reader.seen.contains(modification.as_str()))
        .map(String::as_str)
        .collect::<Vec<_>>();
    if !absent.is_empty() {
        return Err(invalid_input(format!(
            "modification {} not found in any localization file",
            absent.join(", ")
        )));
    }
    Ok((reader.sites, reader.counts))
}

struct SiteReader<'a> {
    proteins: Fasta,
    features_path: &'a Path,
    /// Read from `features_path` when a PSM first needs it.
    features: Option<FeatureIndex>,
    modifications: &'a [String],
    targets: &'a ModificationTargets,
    max_local_flr: f64,
    min_site_probability: f64,
    sites: Vec<LocalizedSite>,
    counts: LocalizationCounts,
    seen: HashSet<String>,
    /// The placements of each feature and modification.
    feature_sites: HashMap<(i64, String), FeaturePlacements>,
}

/// The (protein, position) placements of one modification on one feature by any
/// of its PSMs, and the most placed by a single PSM.
type FeaturePlacements = (BTreeSet<(String, u32)>, usize);

struct PsmColumns<'a> {
    psm_id: Option<&'a dyn Array>,
    feature_id: Option<&'a dyn Array>,
    sequence: &'a dyn Array,
    anchor: Option<&'a dyn Array>,
    candidates: &'a dyn Array,
    modifications: Option<&'a dyn Array>,
    is_decoy: Option<&'a dyn Array>,
}

impl PsmColumns<'_> {
    fn is_decoy(&self, row: usize) -> Result<bool> {
        Ok(self
            .is_decoy
            .map(|column| optional_bool(column, row, "is_decoy"))
            .transpose()?
            .flatten()
            .unwrap_or(false))
    }

    fn sequence(&self, row: usize) -> Result<String> {
        optional_string_value(self.sequence, row, "sequence")?
            .ok_or_else(|| invalid_input(format!("localization sequence is null at row {row}")))
    }
}

impl SiteReader<'_> {
    fn read_file(&mut self, path: &Path) -> Result<()> {
        for batch in projected_batches(path, COLUMNS, "localization")? {
            self.read_batch(&batch?)?;
        }
        Ok(())
    }

    fn read_batch(&mut self, batch: &RecordBatch) -> Result<()> {
        let optional = |name: &str| batch.column_by_name(name).map(|column| column.as_ref());
        let columns = PsmColumns {
            psm_id: optional("psm_id"),
            feature_id: optional("feature_id"),
            sequence: required_column(batch, "sequence")?,
            anchor: optional("anchor_protein"),
            candidates: required_column(batch, "modification_candidates")?,
            modifications: optional("modifications"),
            is_decoy: optional("is_decoy"),
        };
        if columns.feature_id.is_none() {
            if columns.psm_id.is_none() {
                return Err(invalid_input(
                    "localization file has neither `feature_id` nor `psm_id` to link its PSMs to features",
                ));
            }
            if self.features()?.psm_features.is_none() {
                return Err(invalid_input(format!(
                    "localization file has no `feature_id` and QPX feature parquet `{}` lists no `psm_ids` to link its PSMs to features",
                    self.features_path.display()
                )));
            }
        }
        for row in 0..batch.num_rows() {
            self.read_row(&columns, row)?;
        }
        Ok(())
    }

    fn read_row(&mut self, columns: &PsmColumns<'_>, row: usize) -> Result<()> {
        self.counts.psms += 1;
        let mut candidates = read_candidates(columns.candidates, row)?;
        self.note_seen(&candidates);
        if columns.is_decoy(row)? {
            self.counts.decoys += 1;
            return Ok(());
        }
        let unplaced = self.add_uncovered(columns, row, &mut candidates)?;
        let (kept, localized) = self.placement(&candidates);
        if kept.is_empty() && !unplaced {
            return Ok(());
        }
        if unplaced || !localized {
            self.counts.not_localized += 1;
            return Ok(());
        }
        let Some(feature_id) = self.feature_of(columns, row)? else {
            self.counts.no_feature += 1;
            return Ok(());
        };
        let Some(anchor) = self.anchor_of(columns, row, feature_id)? else {
            self.counts.no_anchor += 1;
            return Ok(());
        };
        self.place(feature_id, &columns.sequence(row)?, &anchor, &kept)
    }

    fn note_seen(&mut self, candidates: &[Candidate]) {
        for accession in candidates.iter().filter_map(|c| c.accession.as_deref()) {
            if self.is_requested(accession) && !self.seen.contains(accession) {
                self.seen.insert(accession.to_owned());
            }
        }
    }

    /// Adds as assigned candidates the positions of each requested modification that
    /// the PSM's `modifications` lists but no candidate covers, when they are exactly
    /// the positions the SDRF allows on the peptide; returns whether a modification
    /// was left unplaced because they differ.
    fn add_uncovered(
        &mut self,
        columns: &PsmColumns<'_>,
        row: usize,
        candidates: &mut Vec<Candidate>,
    ) -> Result<bool> {
        let Some(column) = columns.modifications else {
            return Ok(false);
        };
        let mut unplaced = false;
        for (accession, positions) in read_modifications(column, row)? {
            let covered = candidates
                .iter()
                .any(|candidate| candidate.accession.as_deref() == Some(accession.as_str()));
            if positions.is_empty() || covered || !self.is_requested(&accession) {
                continue;
            }
            self.seen.insert(accession.clone());
            let listed = positions.iter().copied().collect::<BTreeSet<_>>();
            if self.targets.positions(&accession, &columns.sequence(row)?) != listed {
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

    /// The PSM's `feature_id`, or else the feature whose `psm_ids` list its `psm_id`.
    fn feature_of(&mut self, columns: &PsmColumns<'_>, row: usize) -> Result<Option<i64>> {
        let own = columns
            .feature_id
            .map(|column| optional_i64(column, row, "feature_id"))
            .transpose()?
            .flatten();
        if own.is_some() {
            return Ok(own);
        }
        let Some(psm_id) = columns
            .psm_id
            .map(|column| optional_i64(column, row, "psm_id"))
            .transpose()?
            .flatten()
        else {
            return Ok(None);
        };
        Ok(self
            .features()?
            .psm_features
            .as_ref()
            .and_then(|links| links.get(&psm_id).copied()))
    }

    /// The PSM's `anchor_protein`, or else that of its feature.
    fn anchor_of(
        &mut self,
        columns: &PsmColumns<'_>,
        row: usize,
        feature_id: i64,
    ) -> Result<Option<String>> {
        let own = columns
            .anchor
            .map(|column| optional_string_value(column, row, "anchor_protein"))
            .transpose()?
            .flatten();
        if own.is_some() {
            return Ok(own);
        }
        Ok(self.features()?.anchors.get(&feature_id).cloned())
    }

    fn features(&mut self) -> Result<&FeatureIndex> {
        let index = match self.features.take() {
            Some(index) => index,
            None => FeatureIndex::read(self.features_path)?,
        };
        Ok(self.features.insert(index))
    }

    fn place(
        &mut self,
        feature_id: i64,
        sequence: &str,
        anchor: &str,
        kept: &[&Candidate],
    ) -> Result<()> {
        let peptide = merge_isoleucine(sequence);
        let Some((protein, start)) = self
            .proteins
            .get(anchor.trim())
            .filter(|_| !peptide.is_empty())
            .and_then(|protein| Some((protein, protein.merged.find(&peptide)?)))
        else {
            self.counts.protein_missing += 1;
            return Ok(());
        };
        if protein
            .merged
            .get(start + 1..)
            .is_some_and(|rest| rest.contains(&peptide))
        {
            self.counts.repeated_peptide += 1;
        }
        let placed = protein_sites(protein, start, peptide.len(), kept)?;
        let name = protein.name.clone();
        let per_modification = self.record_placements(feature_id, &name, &placed);
        let multiplicity = |modification: &str| {
            u8::try_from(per_modification.get(modification).copied().unwrap_or(0))
                .unwrap_or(u8::MAX)
                .min(MAX_MULTIPLICITY)
        };
        let sites = placed
            .iter()
            .map(|(position, residue, modification)| LocalizedSite {
                feature_id,
                protein: name.clone(),
                residue: *residue,
                position: *position,
                modification: modification.clone(),
                multiplicity: multiplicity(modification),
            })
            .collect::<Vec<_>>();
        self.sites.extend(sites);
        Ok(())
    }

    /// Record the placements of one PSM on its feature; returns the number of sites
    /// of each modification on the PSM.
    fn record_placements(
        &mut self,
        feature_id: i64,
        protein: &str,
        placed: &BTreeSet<(u32, char, String)>,
    ) -> HashMap<String, usize> {
        let mut per_modification = HashMap::<String, usize>::new();
        for (_, _, modification) in placed {
            *per_modification.entry(modification.clone()).or_default() += 1;
        }
        for (position, _, modification) in placed {
            let (positions, most) = self
                .feature_sites
                .entry((feature_id, modification.clone()))
                .or_default();
            positions.insert((protein.to_owned(), *position));
            let count = per_modification.get(modification).copied().unwrap_or(0);
            *most = (*most).max(count);
        }
        per_modification
    }

    /// The placed candidates of every requested modification on one PSM, and whether
    /// every placed modification passes its cut.
    fn placement<'c>(&self, candidates: &'c [Candidate]) -> (Vec<&'c Candidate>, bool) {
        let mut placed = Vec::new();
        let mut localized = true;
        for modification in self.modifications {
            let group = candidates
                .iter()
                .filter(|candidate| candidate.accession.as_deref() == Some(modification.as_str()))
                .collect::<Vec<_>>();
            let assigned = group.iter().filter(|candidate| candidate.assigned).count();
            if assigned == 0 {
                continue;
            }
            let (kept, passes) = self.place_modification(group, assigned);
            placed.extend(kept);
            localized &= passes;
        }
        (placed, localized)
    }

    /// The placed candidates of one modification with `sites` assigned candidates, and
    /// whether they pass the local FLR cut (LucXor) or the site probability cut.
    fn place_modification<'c>(
        &self,
        mut group: Vec<&'c Candidate>,
        sites: usize,
    ) -> (Vec<&'c Candidate>, bool) {
        if group
            .iter()
            .any(|candidate| candidate.local_flr.is_some() || candidate.site_score.is_some())
        {
            let passes = self.passes_local_flr(&group);
            if group.iter().any(|candidate| candidate.site_score.is_some()) {
                best_first(&mut group, |candidate| candidate.site_score);
                group.truncate(sites);
            } else {
                group.retain(|candidate| candidate.assigned);
            }
            return (group, passes);
        }
        if group
            .iter()
            .all(|candidate| candidate.probability.is_none())
        {
            let passes = group.len() == sites;
            group.retain(|candidate| candidate.assigned);
            return (group, passes);
        }
        if group
            .iter()
            .any(|candidate| candidate.assigned && candidate.probability.is_none())
        {
            group.retain(|candidate| candidate.assigned);
            return (group, false);
        }
        best_first(&mut group, |candidate| candidate.probability);
        group.truncate(sites);
        let passes = group.iter().all(|candidate| {
            candidate
                .probability
                .is_some_and(|probability| probability >= self.min_site_probability)
        });
        (group, passes)
    }

    /// LucXor reports one local FLR per PSM; the largest value over the candidates is
    /// used so a value written on only some candidates still applies.
    fn passes_local_flr(&self, group: &[&Candidate]) -> bool {
        let mut flrs = group
            .iter()
            .filter_map(|candidate| candidate.local_flr)
            .peekable();
        flrs.peek().is_some() && flrs.all(|flr| flr <= self.max_local_flr)
    }

    /// Features with a modification placed on more residues than any one PSM carries.
    fn conflicting_features(&self) -> usize {
        self.feature_sites
            .iter()
            .filter(|(_, (positions, most))| positions.len() > *most)
            .map(|((feature_id, _), _)| *feature_id)
            .collect::<HashSet<_>>()
            .len()
    }

    fn is_requested(&self, accession: &str) -> bool {
        self.modifications
            .iter()
            .any(|modification| modification == accession)
    }
}

fn check_cuts(max_local_flr: f64, min_site_probability: f64) -> Result<()> {
    if max_local_flr.is_nan() || max_local_flr < 0.0 {
        return Err(invalid_input(format!(
            "maximum local FLR must be a non-negative number, got {max_local_flr}"
        )));
    }
    if !(0.0..=1.0).contains(&min_site_probability) {
        return Err(invalid_input(format!(
            "minimum site probability must be between 0 and 1, got {min_site_probability}"
        )));
    }
    Ok(())
}

/// Sorts candidates by a score, highest first; a missing or NaN score is lowest and
/// ties keep assigned candidates first.
fn best_first(group: &mut [&Candidate], score: impl Fn(&Candidate) -> Option<f64>) {
    let key = |candidate: &Candidate| {
        score(candidate)
            .filter(|value| !value.is_nan())
            .unwrap_or(f64::NEG_INFINITY)
    };
    group.sort_by(|left, right| {
        key(right)
            .total_cmp(&key(left))
            .then(right.assigned.cmp(&left.assigned))
    });
}

/// The protein position, residue and modification of each kept candidate of a
/// peptide that starts at `start` (0-based) in `protein`.
fn protein_sites(
    protein: &Protein,
    start: usize,
    length: usize,
    kept: &[&Candidate],
) -> Result<BTreeSet<(u32, char, String)>> {
    let residues = protein.sequence.as_bytes();
    let mut placed = BTreeSet::new();
    for candidate in kept {
        // Terminal candidates (0 and past the last residue) are no residue site.
        let Some(offset) = usize::try_from(candidate.position)
            .ok()
            .and_then(|position| position.checked_sub(1))
            .filter(|offset| *offset < length)
        else {
            continue;
        };
        let index = start + offset;
        let position = u32::try_from(index + 1).map_err(|_| {
            invalid_input(format!(
                "protein position overflows u32 in `{}`",
                protein.name
            ))
        })?;
        let modification = candidate.accession.clone().unwrap_or_default();
        placed.insert((position, char::from(residues[index]), modification));
    }
    Ok(placed)
}

fn required_column<'a>(batch: &'a RecordBatch, name: &str) -> Result<&'a dyn Array> {
    batch
        .column_by_name(name)
        .map(|column| column.as_ref())
        .ok_or_else(|| invalid_input(format!("missing localization column `{name}`")))
}

fn invalid_input(message: impl Into<String>) -> MokumeError {
    MokumeError::InvalidInput {
        message: message.into(),
    }
}
