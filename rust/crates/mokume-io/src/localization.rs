//! Site localizations from QPX PSM files, placed on protein positions.

use std::path::{Path, PathBuf};

use mokume_core::{MokumeError, Result};

/// One localized modification site carried by one PSM.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalizedSite {
    pub feature_id: i64,
    pub protein: String,
    pub residue: char,
    pub position: u32,
    pub modification: String,
    pub multiplicity: u8,
}

/// What happened to the PSMs read from the localization files.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LocalizationCounts {
    pub psms: usize,
    pub decoys: usize,
    pub not_localized: usize,
    pub protein_missing: usize,
    pub repeated_peptide: usize,
}

pub fn read_localized_sites(
    _files: &[PathBuf],
    _fasta: &Path,
    _modifications: &[String],
    _max_local_flr: f64,
) -> Result<(Vec<LocalizedSite>, LocalizationCounts)> {
    Err(MokumeError::NotImplemented {
        stage: "localization",
    })
}
