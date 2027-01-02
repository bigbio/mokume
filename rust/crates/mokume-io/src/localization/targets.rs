//! Where a modification can sit on a peptide as searched, from the SDRF
//! `comment[modification parameters]` (`AC` accession, `PP` position, `TA` residues)
//! of each data file.

use std::collections::{BTreeSet, HashMap};

use crate::sdrf::{SdrfRawTable, normalize_file_key};

const MODIFICATION_PARAMETERS: &str = "comment[modification parameters]";
const DATA_FILE: &str = "comment[data file]";
const ALIASES: [&str; 3] = ["comment[file uri]", "assay name", "run accession"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Terminus {
    Anywhere,
    /// `Any N-term`: the first residue of any peptide.
    PeptideN,
    /// `Any C-term`: the last residue of any peptide.
    PeptideC,
    /// `Protein N-term`: only a peptide that starts the protein.
    ProteinN,
    /// `Protein C-term`: only a peptide that ends the protein.
    ProteinC,
}

/// Whether a peptide starts and ends its protein. A peptide starts the protein at
/// its first residue, or at the second after the initiator methionine is removed.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub(crate) struct ProteinEnds {
    pub(crate) n: bool,
    pub(crate) c: bool,
}

/// One searched specificity: residues (`TA`) at a position (`PP`); a terminal one
/// without residues is the terminus itself.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Target {
    terminus: Terminus,
    residues: Option<Vec<char>>,
}

/// The searched specificities of the requested modifications, per data file.
#[derive(Debug, Clone, Default)]
pub struct ModificationTargets {
    /// Keyed by [`normalize_file_key`] of `comment[data file]`, then by modification.
    runs: HashMap<String, HashMap<String, Vec<Target>>>,
    /// Other names of a data file, as the SDRF lookup accepts them: the
    /// normalized `comment[file uri]`, `assay name` or `run accession`, mapped
    /// to its data-file key. The first row of a reused name wins.
    aliases: HashMap<String, String>,
}

/// The specificities searched in one data file.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RunTargets<'a>(&'a HashMap<String, Vec<Target>>);

impl ModificationTargets {
    /// The specificities of `modifications` (accessions, matched ignoring case) in the
    /// `comment[modification parameters]` cells of each SDRF row, kept per data file.
    pub fn from_sdrf(sdrf: &SdrfRawTable, modifications: &[String]) -> Self {
        let mut runs = HashMap::<String, HashMap<String, Vec<Target>>>::new();
        let Some(data_file) = sdrf.column_index(DATA_FILE) else {
            return Self::default();
        };
        let columns = sdrf
            .headers()
            .iter()
            .enumerate()
            .filter(|(_, header)| header.as_str() == MODIFICATION_PARAMETERS)
            .map(|(column, _)| column)
            .collect::<Vec<_>>();
        for row in 0..sdrf.row_count() {
            // A TMT data file spans several rows; they share one search.
            let run = runs
                .entry(normalize_file_key(sdrf.cell(row, data_file)))
                .or_default();
            for &column in &columns {
                let Some((accession, target)) = parse_parameters(sdrf.cell(row, column)) else {
                    continue;
                };
                let Some(modification) = modifications
                    .iter()
                    .find(|modification| modification.eq_ignore_ascii_case(accession))
                else {
                    continue;
                };
                let known = run.entry(modification.clone()).or_default();
                if !known.contains(&target) {
                    known.push(target);
                }
            }
        }
        let mut aliases = HashMap::new();
        let alias_columns = ALIASES
            .iter()
            .filter_map(|name| sdrf.column_index(name))
            .collect::<Vec<_>>();
        for row in 0..sdrf.row_count() {
            let key = normalize_file_key(sdrf.cell(row, data_file));
            for &column in &alias_columns {
                let alias = normalize_file_key(sdrf.cell(row, column));
                if !alias.is_empty() && !runs.contains_key(&alias) {
                    aliases.entry(alias).or_insert_with(|| key.clone());
                }
            }
        }
        Self { runs, aliases }
    }

    /// The specificities searched in the data file of a QPX `run_file_name`, or `None`
    /// when the SDRF lists no such data file.
    pub(crate) fn run(&self, run_file_name: &str) -> Option<RunTargets<'_>> {
        let key = normalize_file_key(run_file_name);
        let key = self.aliases.get(&key).unwrap_or(&key);
        self.runs.get(key).map(RunTargets)
    }
}

impl RunTargets<'_> {
    /// Whether a specificity of `modification` depends on where the peptide sits in
    /// its protein.
    pub(crate) fn needs_protein_ends(&self, modification: &str) -> bool {
        self.0
            .get(modification)
            .into_iter()
            .flatten()
            .any(|target| matches!(target.terminus, Terminus::ProteinN | Terminus::ProteinC))
    }

    /// The positions of `sequence` where `modification` can sit, numbered as QPX
    /// positions (0 the N-terminus, past the last residue the C-terminus); empty when
    /// the data file's search does not list the modification.
    pub(crate) fn positions(
        &self,
        modification: &str,
        sequence: &str,
        ends: ProteinEnds,
    ) -> BTreeSet<i32> {
        let residues = sequence.chars().collect::<Vec<_>>();
        self.0
            .get(modification)
            .into_iter()
            .flatten()
            .flat_map(|target| target.positions(&residues, ends))
            .collect()
    }
}

impl Target {
    /// The positions of a peptide with these residues that this specificity allows.
    fn positions(&self, residues: &[char], ends: ProteinEnds) -> Vec<i32> {
        let last = i32::try_from(residues.len()).unwrap_or(i32::MAX);
        let terminus = match self.terminus {
            Terminus::ProteinN if !ends.n => return Vec::new(),
            Terminus::ProteinC if !ends.c => return Vec::new(),
            Terminus::ProteinN => Terminus::PeptideN,
            Terminus::ProteinC => Terminus::PeptideC,
            terminus => terminus,
        };
        let range = match (terminus, &self.residues) {
            (Terminus::PeptideN, None) => return vec![0],
            (Terminus::PeptideC, None) => return vec![last + 1],
            (Terminus::PeptideN, Some(_)) => 1..=1,
            (Terminus::PeptideC, Some(_)) => last..=last,
            _ => 1..=last,
        };
        range
            .filter(|position| self.fits(residues, *position))
            .collect()
    }

    /// Whether the residue at a 1-based position can carry the modification; without
    /// `TA` any residue can.
    fn fits(&self, residues: &[char], position: i32) -> bool {
        let Some(residue) = usize::try_from(position - 1)
            .ok()
            .and_then(|index| residues.get(index))
        else {
            return false;
        };
        self.residues
            .as_ref()
            .is_none_or(|allowed| allowed.contains(&residue.to_ascii_uppercase()))
    }
}

/// The accession and specificity of one `key=value;...` modification parameters cell.
fn parse_parameters(cell: &str) -> Option<(&str, Target)> {
    let mut accession = None;
    let mut terminus = Terminus::Anywhere;
    let mut residues = None;
    for field in cell.split(';') {
        let Some((key, value)) = field.split_once('=') else {
            continue;
        };
        let value = value.trim();
        match key.trim().to_ascii_uppercase().as_str() {
            "AC" => accession = Some(value),
            "PP" => terminus = terminus_of(value),
            "TA" => {
                residues = Some(
                    value
                        .chars()
                        .filter(char::is_ascii_alphabetic)
                        .map(|residue| residue.to_ascii_uppercase())
                        .collect(),
                );
            }
            _ => {}
        }
    }
    Some((accession?, Target { terminus, residues }))
}

/// `Protein N-term` and `Protein C-term` are the protein termini, the other N-term
/// and C-term forms (`Any N-term`) the peptide termini, anything else (`Anywhere`)
/// any residue.
fn terminus_of(position: &str) -> Terminus {
    let position = position.to_ascii_lowercase();
    let protein = position.starts_with("protein");
    if position.ends_with("n-term") {
        if protein {
            Terminus::ProteinN
        } else {
            Terminus::PeptideN
        }
    } else if position.ends_with("c-term") {
        if protein {
            Terminus::ProteinC
        } else {
            Terminus::PeptideC
        }
    } else {
        Terminus::Anywhere
    }
}
