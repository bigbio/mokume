//! Where a modification can sit on a peptide as searched, from the SDRF
//! `comment[modification parameters]` (`AC` accession, `PP` position, `TA` residues).

use std::collections::{BTreeSet, HashMap};

use crate::sdrf::SdrfRawTable;

const MODIFICATION_PARAMETERS: &str = "comment[modification parameters]";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Terminus {
    Anywhere,
    N,
    C,
}

/// One searched specificity: residues (`TA`) at a position (`PP`); a terminal one
/// without residues is the terminus itself.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Target {
    terminus: Terminus,
    residues: Option<Vec<char>>,
}

/// The searched specificities of the requested modifications.
#[derive(Debug, Clone, Default)]
pub struct ModificationTargets {
    targets: HashMap<String, Vec<Target>>,
}

impl ModificationTargets {
    /// The specificities of `modifications` (accessions, matched ignoring case) in every
    /// `comment[modification parameters]` cell of the SDRF.
    pub fn from_sdrf(sdrf: &SdrfRawTable, modifications: &[String]) -> Self {
        let mut targets = HashMap::<String, Vec<Target>>::new();
        let columns = sdrf
            .headers()
            .iter()
            .enumerate()
            .filter(|(_, header)| header.as_str() == MODIFICATION_PARAMETERS)
            .map(|(column, _)| column);
        for column in columns {
            for row in 0..sdrf.row_count() {
                let Some((accession, target)) = parse_parameters(sdrf.cell(row, column)) else {
                    continue;
                };
                let Some(modification) = modifications
                    .iter()
                    .find(|modification| modification.eq_ignore_ascii_case(accession))
                else {
                    continue;
                };
                let known = targets.entry(modification.clone()).or_default();
                if !known.contains(&target) {
                    known.push(target);
                }
            }
        }
        Self { targets }
    }

    /// The positions of `sequence` where `modification` can sit, numbered as QPX
    /// positions (0 the N-terminus, past the last residue the C-terminus); empty when
    /// the SDRF does not list the modification.
    pub(crate) fn positions(&self, modification: &str, sequence: &str) -> BTreeSet<i32> {
        let residues = sequence.chars().collect::<Vec<_>>();
        self.targets
            .get(modification)
            .into_iter()
            .flatten()
            .flat_map(|target| target.positions(&residues))
            .collect()
    }
}

impl Target {
    /// The positions of a peptide with these residues that this specificity allows.
    fn positions(&self, residues: &[char]) -> Vec<i32> {
        let last = i32::try_from(residues.len()).unwrap_or(i32::MAX);
        let range = match (self.terminus, &self.residues) {
            (Terminus::N, None) => return vec![0],
            (Terminus::C, None) => return vec![last + 1],
            (Terminus::N, Some(_)) => 1..=1,
            (Terminus::C, Some(_)) => last..=last,
            (Terminus::Anywhere, _) => 1..=last,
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

/// `Any N-term` and `Protein N-term` are the N-terminus, their C-term forms the
/// C-terminus, anything else (`Anywhere`) any residue.
fn terminus_of(position: &str) -> Terminus {
    let position = position.to_ascii_lowercase();
    if position.ends_with("n-term") {
        Terminus::N
    } else if position.ends_with("c-term") {
        Terminus::C
    } else {
        Terminus::Anywhere
    }
}
