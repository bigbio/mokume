//! FASTA proteins for placing peptide sites on protein positions.

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use mokume_core::{MokumeError, Result};

use crate::protein_groups::parse_protein_accession;

/// A FASTA protein and its copy with I merged into L, for matching peptides.
pub(super) struct Protein {
    /// Name written in [`super::LocalizedSite::protein`].
    pub(super) name: String,
    pub(super) sequence: String,
    pub(super) merged: String,
}

/// The proteins of a FASTA file.
#[derive(Default)]
pub(super) struct Fasta {
    /// Keyed by the first token of the FASTA header (`sp|ACC|NAME`).
    proteins: HashMap<String, Protein>,
    /// The header token of each protein name (`ACC`), or `None` when several
    /// entries share the name.
    names: HashMap<String, Option<String>>,
}

impl Fasta {
    /// The protein of a FASTA header token (`sp|P1|X`) or of its accession (`P1`).
    pub(super) fn get(&self, anchor: &str) -> Option<&Protein> {
        self.proteins
            .get(anchor)
            .or_else(|| self.proteins.get(self.names.get(anchor)?.as_ref()?))
    }

    /// The first entry of a repeated identifier wins.
    fn insert(&mut self, identifier: String, sequence: String) {
        if let Entry::Vacant(entry) = self.proteins.entry(identifier) {
            let protein = Protein::new(entry.key(), sequence);
            self.names
                .entry(protein.name.clone())
                .and_modify(|identifier| *identifier = None)
                .or_insert_with(|| Some(entry.key().clone()));
            entry.insert(protein);
        }
    }
}

pub(super) fn read_fasta(path: &Path) -> Result<Fasta> {
    let io_error = |source: std::io::Error| MokumeError::Io {
        path: path.to_path_buf(),
        source,
    };
    if !path.exists() {
        return Err(MokumeError::MissingInput {
            path: path.to_path_buf(),
        });
    }
    let reader = BufReader::new(File::open(path).map_err(io_error)?);
    let mut fasta = Fasta::default();
    let mut current: Option<(String, String)> = None;
    for line in reader.lines() {
        let line = line.map_err(io_error)?;
        let line = line.trim();
        if let Some(header) = line.strip_prefix('>') {
            if let Some((identifier, sequence)) = current.take() {
                fasta.insert(identifier, sequence);
            }
            let identifier = header.split_whitespace().next().unwrap_or_default();
            current = Some((identifier.to_owned(), String::new()));
        } else if let Some((_, sequence)) = current.as_mut() {
            sequence.push_str(&line.to_ascii_uppercase());
        }
    }
    if let Some((identifier, sequence)) = current {
        fasta.insert(identifier, sequence);
    }
    Ok(fasta)
}

impl Protein {
    fn new(identifier: &str, sequence: String) -> Self {
        let merged = merge_isoleucine(&sequence);
        Self {
            name: protein_name(identifier),
            sequence,
            merged,
        }
    }
}

/// The accession of a FASTA identifier with its prefix kept: `sp|P1|X` -> `P1`,
/// `CON_sp|P1|X` and `CON_sp|CON_P1|X` -> `CON_P1`, anything else as
/// [`parse_protein_accession`] names it.
fn protein_name(identifier: &str) -> String {
    let prefixed = identifier.split_once('|').and_then(|(database, rest)| {
        let (prefix, database) = database.rsplit_once('_')?;
        let accession = parse_protein_accession(&format!("{database}|{rest}")).to_owned();
        let prefix = format!("{prefix}_");
        (accession != database).then(|| {
            if accession.starts_with(&prefix) {
                accession
            } else {
                prefix + &accession
            }
        })
    });
    prefixed.unwrap_or_else(|| parse_protein_accession(identifier).to_owned())
}

/// The sequence with every I written as L (the two residues have the same mass).
pub(super) fn merge_isoleucine(sequence: &str) -> String {
    sequence.replace('I', "L")
}
