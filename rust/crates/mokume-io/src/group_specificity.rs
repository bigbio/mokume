//! Group specificity of QPX features. Mokume quantifies protein groups, so a
//! peptide counts as unique when it is unique to its group, as in MaxQuant's
//! "Unique (Groups)". QPX marks `unique` true only for a peptide of a
//! one-protein group, and some converters only when the peptide maps to no
//! other protein, so a peptide reads as shared even when no protein of another
//! group has it. Such a peptide is group-specific when its `is_group_unique`
//! (QPX specification 1.5) says so, or, without that value, when the pepmap
//! view beside the feature file maps it to its group and to no protein of
//! another group of the file.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::path::{Path, PathBuf};

use mokume_core::{MokumeError, Result};
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::{ArrowReaderMetadata, ParquetRecordBatchReaderBuilder};

use crate::qpx::{PROTEIN_GROUP_FIELDS, list_string_values, required_string_value};
use crate::{ProteinGroupOrders, QpxFeatureRecord, parse_protein_accession};

/// The first QPX specification whose `unique` is true only for a peptide of a
/// one-protein group.
const ONE_PROTEIN_UNIQUE: (u32, u32) = (1, 3);
/// The specification whose definition `unique` follows in a file that QPX
/// rewrote: a rewrite keeps the values but stamps its own `qpx_version`.
const UNIQUE_DEFINITION_KEY: &str = "qpx.unique_definition";
/// The first QPX release whose OpenMS consensusXML converter resolves a
/// feature's group from all its protein evidence and sets `unique` from the
/// group's size; earlier releases took the group of the first evidence.
const OPENMS_GROUP_UNIQUE: (u32, u32, u32, bool) = (1, 1, 4, true);
/// Converters that write no pepmap and mark every peptide of a multi-protein
/// group `unique = false`, whatever specification their files state: the group
/// is all their files say about a peptide. `quantms` is the name of
/// `quantms-msstats` before QPX 1.1.
const WITHOUT_PEPMAP: [&str; 5] = [
    "cdap",
    "openms-consensus",
    "quantms",
    "quantms-msstats",
    "spectronaut",
];
/// The column `qpxc merge` adds to the feature files it writes: the source of
/// a row.
const MERGE_SOURCE_COLUMN: &str = "source_dataset";

/// How [`GroupSpecificPeptides::classify`] decided a feature.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GroupSpecificity {
    /// `unique` is kept: the file's `unique` does not mark one-protein groups
    /// only, `unique` is not false, or nothing maps the peptide of a
    /// `unique = false` one-protein group.
    Unchanged,
    /// `is_group_unique` is true where `unique` is not: unique to the group.
    ByColumn,
    /// The pepmap maps the peptide to its group and to no protein of another
    /// group: unique to the group.
    ByPepmap,
    /// The converter writes no pepmap, so the group decides: unique to it.
    WithoutPepmap,
    /// `is_group_unique` is false, or the pepmap maps the peptide to a protein
    /// of another group, which may be a member of its own group that another
    /// group also lists.
    Shared,
    /// Without a mapping, the group shares a member with another group of the
    /// file, so the group cannot tell whether the peptide is in both.
    NotOneGroup,
    /// No pepmap maps the peptide of a multi-protein group to its group, though
    /// its converter records the mapping there: `unique` is kept.
    NoMapping,
}

/// Decides which features are unique to their protein group, for one QPX
/// feature file.
#[derive(Debug, Default)]
pub struct GroupSpecificPeptides {
    applies: bool,
    creator: Option<String>,
    /// The converter writes no pepmap, so its groups decide.
    group_decides: bool,
    pepmap_path: Option<PathBuf>,
    /// Sequence -> the proteins it maps to.
    pepmap: Option<HashMap<String, Vec<String>>>,
}

impl GroupSpecificPeptides {
    /// For the feature file at `path`: applies when its `unique` is true only
    /// for a peptide of a one-protein group, with the sibling
    /// `<prefix>.pepmap.parquet` when there is one.
    pub fn from_path(path: &Path) -> Result<Self> {
        let footer = Footer::read(path)?;
        if !footer.one_protein_unique {
            return Ok(Self::default());
        }
        let pepmap_path = sibling_pepmap(path, footer.merged);
        let pepmap = pepmap_path.as_deref().map(read_pepmap).transpose()?;
        Ok(Self {
            applies: true,
            group_decides: footer
                .creator
                .as_deref()
                .is_some_and(|creator| WITHOUT_PEPMAP.contains(&creator)),
            creator: footer.creator,
            pepmap_path,
            pepmap,
        })
    }

    pub fn applies(&self) -> bool {
        self.applies
    }

    /// The footer `creator` of the feature file.
    pub fn creator(&self) -> Option<&str> {
        self.creator.as_deref()
    }

    pub fn pepmap_path(&self) -> Option<&Path> {
        self.pepmap_path.as_deref()
    }

    /// Set `unique` of a feature to whether its peptide is unique to its
    /// protein group, which is what quantifying the group needs; `groups`
    /// holds the lists of the file.
    pub fn classify(
        &self,
        feature: &mut QpxFeatureRecord,
        groups: &ProteinGroupOrders,
    ) -> GroupSpecificity {
        if !self.applies {
            return GroupSpecificity::Unchanged;
        }
        if let Some(specificity) = in_no_listed_group(feature, groups) {
            return specificity;
        }
        // `is_group_unique` is the converter's verdict; the pepmap is the
        // fallback for rows without one.
        if let Some(group_unique) = feature.is_group_unique {
            return by_column(feature, group_unique);
        }
        if feature.unique != Some(false) {
            return GroupSpecificity::Unchanged;
        }
        let members = group_members(feature);
        if members.is_empty() {
            return GroupSpecificity::Unchanged;
        }
        // Groups may overlap (DIA-NN without protein inference reports `A` and
        // `A;B`), so a member counts as in another group when another list has
        // it; a protein in no list of the file is in no other group.
        let in_another_group = |accession: &str| {
            groups.lists_with(accession) > usize::from(members.contains(accession))
        };
        let mapped = self
            .pepmap
            .as_ref()
            .and_then(|pepmap| pepmap.get(&feature.sequence))
            .map_or(&[][..], Vec::as_slice);
        let specificity = if mapped.iter().any(|accession| in_another_group(accession)) {
            return GroupSpecificity::Shared;
        } else if mapped
            .iter()
            .any(|accession| members.contains(accession.as_str()))
        {
            GroupSpecificity::ByPepmap
        } else if members.len() < 2 {
            // Without a mapping, nothing shows the peptide is in this group only.
            return GroupSpecificity::Unchanged;
        } else if !self.group_decides {
            // A mapping without a member of the group says nothing about it.
            return GroupSpecificity::NoMapping;
        } else if members.iter().any(|member| in_another_group(member)) {
            return GroupSpecificity::NotOneGroup;
        } else {
            GroupSpecificity::WithoutPepmap
        };
        feature.unique = Some(true);
        specificity
    }
}

/// Set `unique` of `feature` to its `is_group_unique`, `group_unique`.
fn by_column(feature: &mut QpxFeatureRecord, group_unique: bool) -> GroupSpecificity {
    let was_unique = feature.unique == Some(true);
    feature.unique = Some(group_unique);
    match (group_unique, was_unique) {
        (false, _) => GroupSpecificity::Shared,
        (true, true) => GroupSpecificity::Unchanged,
        (true, false) => GroupSpecificity::ByColumn,
    }
}

/// The decision on a row whose group is one protein the feature file does not
/// list alone, as the reader takes the anchor protein as the group of a row
/// without one. The row is in no group the file reports, so it is shared; a
/// file that lists no group keeps its rows as written.
fn in_no_listed_group(
    feature: &mut QpxFeatureRecord,
    groups: &ProteinGroupOrders,
) -> Option<GroupSpecificity> {
    let [accession] = feature.protein_accessions.as_slice() else {
        return None;
    };
    if groups.lists_alone(accession) {
        return None;
    }
    if !groups.lists_any() {
        return Some(GroupSpecificity::Unchanged);
    }
    feature.unique = Some(false);
    Some(GroupSpecificity::Shared)
}

/// The accessions of the protein group of `feature`.
fn group_members(feature: &QpxFeatureRecord) -> HashSet<&str> {
    feature
        .protein_accessions
        .iter()
        .map(|accession| accession.trim())
        .filter(|accession| !parse_protein_accession(accession).is_empty())
        .collect()
}

/// What the footer of a feature file says about its `unique`, and whether the
/// file is part of a view `qpxc merge` wrote.
struct Footer {
    /// `unique` is true only for a peptide of a one-protein group.
    one_protein_unique: bool,
    creator: Option<String>,
    merged: bool,
}

impl Footer {
    fn read(path: &Path) -> Result<Self> {
        let metadata = ArrowReaderMetadata::load(&open_file(path)?, Default::default())
            .map_err(|error| read_error(path, &error))?;
        let entries = metadata.metadata().file_metadata().key_value_metadata();
        let value = |key: &str| {
            entries
                .into_iter()
                .flatten()
                .find(|entry| entry.key == key)
                .and_then(|entry| entry.value.clone())
        };
        Ok(Self {
            one_protein_unique: one_protein_unique(value),
            creator: value("creator"),
            merged: metadata.schema().index_of(MERGE_SOURCE_COLUMN).is_ok(),
        })
    }
}

/// Whether `unique` is true only for a peptide of a one-protein group in the
/// file whose footer entries `value` returns: the rules of the QPX
/// specification ("`unique` in Rewritten Files"), but not for the OpenMS
/// consensusXML conversions before QPX 1.1.4, whose groups cannot decide.
fn one_protein_unique(value: impl Fn(&str) -> Option<String>) -> bool {
    let spec = |key: &str| value(key).as_deref().and_then(parse_spec_version);
    let writer = || {
        value("writer_version")
            .as_deref()
            .and_then(parse_package_version)
    };
    if let Some(definition) = spec(UNIQUE_DEFINITION_KEY) {
        return definition >= ONE_PROTEIN_UNIQUE;
    }
    // A file that states no specification is of 1.0.
    let stated = spec("qpx_version").unwrap_or((1, 0));
    match value("creator").as_deref() {
        // The DIA-NN converter took up the definition together with the decoy
        // flags of its identity composite, which a rewrite by QPX 1.4.0 keeps
        // as it was.
        Some("diann") if stated < (1, 5) => value("identity_composite")
            .is_some_and(|composite| composite.contains("is_library_decoy")),
        _ if stated >= ONE_PROTEIN_UNIQUE => true,
        // QPX 1.3.0 states specification 1.2.
        Some("maxquant") => matches!(writer(), Some((1, 3, ..))),
        Some("openms-consensus") => writer().is_some_and(|writer| writer >= OPENMS_GROUP_UNIQUE),
        Some(creator) => WITHOUT_PEPMAP.contains(&creator),
        None => false,
    }
}

/// `major.minor` of a QPX `qpx_version` stamp; a missing minor is 0.
fn parse_spec_version(value: &str) -> Option<(u32, u32)> {
    let mut parts = value.trim().split('.');
    let major = parts.next()?.parse().ok()?;
    let minor = parts.next().map_or(Some(0), |minor| minor.parse().ok())?;
    Some((major, minor))
}

/// A QPX package version as `(major, minor, patch, release)`. A development or
/// pre-release build (`1.1.4.dev3`, `1.1.4rc1`) sorts before its release; a
/// local label (`1.1.4+local`) is ignored.
fn parse_package_version(value: &str) -> Option<(u32, u32, u32, bool)> {
    let version = value.trim().split('+').next()?;
    let mut parts = version.splitn(3, '.');
    let major = parts.next()?.parse().ok()?;
    let minor = parts.next()?.parse().ok()?;
    let rest = parts.next()?;
    let digits = rest
        .find(|character: char| !character.is_ascii_digit())
        .unwrap_or(rest.len());
    let patch = rest[..digits].parse().ok()?;
    Some((major, minor, patch, digits == rest.len()))
}

/// `<prefix>.pepmap.parquet` beside `<prefix>.feature.parquet`, when it exists.
/// `qpxc merge` writes the features of sources with different identity
/// composites as `<prefix>-1.feature.parquet`, `<prefix>-2...`, one view with
/// one `<prefix>.pepmap.parquet`, which a `merged` part falls back to.
fn sibling_pepmap(feature: &Path, merged: bool) -> Option<PathBuf> {
    let name = feature.file_name()?.to_str()?;
    let prefix = name.strip_suffix("feature.parquet")?;
    if !(prefix.is_empty() || prefix.ends_with('.')) {
        return None;
    }
    let path = feature.with_file_name(format!("{prefix}pepmap.parquet"));
    if path.is_file() {
        return Some(path);
    }
    if !merged {
        return None;
    }
    let (view, part) = prefix.strip_suffix('.')?.rsplit_once('-')?;
    if part.is_empty() || !part.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    let path = feature.with_file_name(format!("{view}.pepmap.parquet"));
    path.is_file().then_some(path)
}

/// Sequence -> the sorted proteins its peptidoforms map to; a peptidoform
/// mapped to no protein adds none.
fn read_pepmap(path: &Path) -> Result<HashMap<String, Vec<String>>> {
    let builder = ParquetRecordBatchReaderBuilder::try_new(open_file(path)?)
        .map_err(|error| read_error(path, &error))?;
    // `pg_accessions` is optional in a pepmap; without it no peptide is mapped.
    let Ok(protein_root) = builder.schema().index_of("pg_accessions") else {
        return Ok(HashMap::new());
    };
    let sequence_root = builder
        .schema()
        .index_of("sequence")
        .map_err(|error| read_error(path, &error))?;
    let projection = ProjectionMask::roots(builder.parquet_schema(), [sequence_root, protein_root]);
    // The projection keeps the file's column order.
    let protein_column = usize::from(sequence_root < protein_root);
    let sequence_column = 1 - protein_column;
    let reader = builder
        .with_projection(projection)
        .build()
        .map_err(|error| read_error(path, &error))?;
    let mut mapped = HashMap::<String, Vec<String>>::new();
    for batch in reader {
        let batch = batch.map_err(|error| read_error(path, &error))?;
        let (sequences, proteins) = (batch.column(sequence_column), batch.column(protein_column));
        for row in 0..batch.num_rows() {
            let accessions = list_string_values(
                proteins.as_ref(),
                row,
                "pg_accessions",
                PROTEIN_GROUP_FIELDS,
            )?;
            if accessions.is_empty() {
                continue;
            }
            let sequence = required_string_value(sequences.as_ref(), row, "sequence")?;
            mapped.entry(sequence).or_default().extend(
                accessions
                    .iter()
                    .map(|accession| accession.trim())
                    .filter(|accession| !accession.is_empty())
                    .map(str::to_owned),
            );
        }
    }
    for accessions in mapped.values_mut() {
        accessions.sort_unstable();
        accessions.dedup();
    }
    Ok(mapped)
}

fn open_file(path: &Path) -> Result<File> {
    File::open(path).map_err(|source| MokumeError::Io {
        path: path.to_path_buf(),
        source,
    })
}

fn read_error(path: &Path, error: &dyn std::fmt::Display) -> MokumeError {
    MokumeError::InvalidInput {
        message: format!("failed to read `{}`: {error}", path.display()),
    }
}

#[cfg(test)]
mod tests;
