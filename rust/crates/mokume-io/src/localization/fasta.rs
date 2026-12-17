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

/// Protein sequences keyed by the first token of the FASTA header (`sp|ACC|NAME`).
pub(super) fn read_fasta(path: &Path) -> Result<HashMap<String, Protein>> {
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
    let mut proteins = HashMap::new();
    let mut current: Option<(String, String)> = None;
    for line in reader.lines() {
        let line = line.map_err(io_error)?;
        let line = line.trim();
        if let Some(header) = line.strip_prefix('>') {
            if let Some((identifier, sequence)) = current.take() {
                insert_protein(&mut proteins, identifier, sequence);
            }
            let identifier = header.split_whitespace().next().unwrap_or_default();
            current = Some((identifier.to_owned(), String::new()));
        } else if let Some((_, sequence)) = current.as_mut() {
            sequence.push_str(&line.to_ascii_uppercase());
        }
    }
    if let Some((identifier, sequence)) = current {
        insert_protein(&mut proteins, identifier, sequence);
    }
    Ok(proteins)
}

/// The first entry of a repeated identifier wins.
fn insert_protein(proteins: &mut HashMap<String, Protein>, identifier: String, sequence: String) {
    if let Entry::Vacant(entry) = proteins.entry(identifier) {
        let protein = Protein::new(entry.key(), sequence);
        entry.insert(protein);
    }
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
/// `CON_sp|P1|X` -> `CON_P1`, anything else as [`parse_protein_accession`] names it.
fn protein_name(identifier: &str) -> String {
    let prefixed = identifier.split_once('|').and_then(|(database, rest)| {
        let (prefix, database) = database.rsplit_once('_')?;
        let accession = parse_protein_accession(&format!("{database}|{rest}")).to_owned();
        (accession != database).then(|| format!("{prefix}_{accession}"))
    });
    prefixed.unwrap_or_else(|| parse_protein_accession(identifier).to_owned())
}

/// The sequence with every I written as L (the two residues have the same mass).
pub(super) fn merge_isoleucine(sequence: &str) -> String {
    sequence.replace('I', "L")
}
