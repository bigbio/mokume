//! Group specificity of QPX features. QPX marks `unique` true only for a
//! peptide of a one-protein group, so a peptide of a multi-protein group reads
//! as shared even when no protein of another group has it. Such a peptide is
//! group-specific, as in MaxQuant's "Unique (Groups)", when the pepmap view
//! beside the feature file maps it to its group and to no protein of another
//! group of the file.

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
/// The first QPX release whose OpenMS consensusXML converter resolves a
/// feature's group from all its protein evidence and sets `unique` from the
/// group's size; earlier releases took the group of the first evidence.
const OPENMS_GROUP_UNIQUE: (u32, u32, u32, bool) = (1, 1, 4, true);
/// Converters that write no pepmap and mark every peptide of a multi-protein
/// group `unique = false`: the group is all their files say about a peptide.
const WITHOUT_PEPMAP: [&str; 4] = ["cdap", "openms-consensus", "quantms-msstats", "spectronaut"];

/// How [`GroupSpecificPeptides::classify`] decided a feature.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GroupSpecificity {
    /// Not a `unique = false` feature of a multi-protein group in a file whose
    /// `unique` marks one-protein groups only: `unique` is kept.
    Unchanged,
    /// The pepmap maps the peptide to its group and to no protein of another
    /// group: unique to the group.
    ByPepmap,
    /// The converter writes no pepmap, so the group decides: unique to it.
    WithoutPepmap,
    /// The pepmap maps the peptide to a protein of another group, which may be
    /// a member of its own group that another group also lists.
    Shared,
    /// Without a mapping, the group shares a member with another group of the
    /// file, so the group cannot tell whether the peptide is in both.
    NotOneGroup,
    /// No pepmap maps the peptide to its group, though its converter records
    /// the mapping there: `unique` is kept.
    NoMapping,
}

/// Decides which `unique = false` features of multi-protein groups are
/// group-specific, for one QPX feature file.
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
        if !footer.one_protein_unique() {
            return Ok(Self::default());
        }
        let pepmap_path = sibling_pepmap(path);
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

    /// Set `unique` of a `unique = false` feature of a multi-protein group to
    /// true when it is group-specific; `groups` holds the lists of the file.
    pub fn classify(
        &self,
        feature: &mut QpxFeatureRecord,
        groups: &ProteinGroupOrders,
    ) -> GroupSpecificity {
        if !self.applies || feature.unique != Some(false) {
            return GroupSpecificity::Unchanged;
        }
        let members = feature
            .protein_accessions
            .iter()
            .map(|accession| accession.trim())
            .filter(|accession| !parse_protein_accession(accession).is_empty())
            .collect::<HashSet<_>>();
        if members.len() < 2 {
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

/// The footer entries that say what `unique` means.
struct Footer {
    spec: Option<(u32, u32)>,
    writer: Option<(u32, u32, u32, bool)>,
    creator: Option<String>,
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
            spec: value("qpx_version").as_deref().and_then(parse_spec_version),
            writer: value("writer_version")
                .as_deref()
                .and_then(parse_package_version),
            creator: value("creator"),
        })
    }

    /// Whether `unique` is true only for a peptide of a one-protein group: from
    /// specification 1.3, and in OpenMS consensusXML conversions from QPX 1.1.4.
    fn one_protein_unique(&self) -> bool {
        self.spec.is_some_and(|spec| spec >= ONE_PROTEIN_UNIQUE)
            || (self.creator.as_deref() == Some("openms-consensus")
                && self
                    .writer
                    .is_some_and(|writer| writer >= OPENMS_GROUP_UNIQUE))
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
fn sibling_pepmap(feature: &Path) -> Option<PathBuf> {
    let name = feature.file_name()?.to_str()?;
    let prefix = name.strip_suffix("feature.parquet")?;
    if !(prefix.is_empty() || prefix.ends_with('.')) {
        return None;
    }
    let path = feature.with_file_name(format!("{prefix}pepmap.parquet"));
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
mod tests {
    use std::sync::Arc;

    use arrow::array::{ArrayRef, ListBuilder, StringArray, StringBuilder, StructBuilder};
    use arrow::datatypes::{DataType, Field, Fields, Schema};
    use arrow::record_batch::RecordBatch;
    use parquet::arrow::ArrowWriter;
    use parquet::file::metadata::KeyValue;
    use parquet::file::properties::WriterProperties;

    use super::*;

    type FooterEntries<'a> = &'a [(&'a str, &'a str)];
    type PepmapRows<'a> = &'a [(&'a str, &'a [&'a str])];

    /// The footer of a conversion by `creator` stamped `spec` by QPX `writer`.
    fn stamp<'a>(spec: &'a str, writer: &'a str, creator: &'a str) -> [(&'a str, &'a str); 3] {
        [
            ("qpx_version", spec),
            ("writer_version", writer),
            ("creator", creator),
        ]
    }

    /// The footer of a QPX 1.4.0 conversion by `creator`.
    fn footer(creator: &str) -> [(&str, &str); 3] {
        stamp("1.4", "1.4.0", creator)
    }

    /// A file of `columns` with `footer` entries.
    fn write(path: &Path, columns: Vec<(&str, ArrayRef)>, footer: FooterEntries<'_>) {
        let schema = Schema::new(
            columns
                .iter()
                .map(|(name, array)| Field::new(*name, array.data_type().clone(), true))
                .collect::<Vec<_>>(),
        );
        let batch = RecordBatch::try_new(
            Arc::new(schema),
            columns.into_iter().map(|(_, array)| array).collect(),
        )
        .unwrap();
        let metadata = footer
            .iter()
            .map(|(key, value)| KeyValue::new((*key).to_owned(), (*value).to_owned()))
            .collect();
        let properties = WriterProperties::builder()
            .set_key_value_metadata(Some(metadata))
            .build();
        let mut writer = ArrowWriter::try_new(
            File::create(path).unwrap(),
            batch.schema(),
            Some(properties),
        )
        .unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
    }

    /// `pg_accessions` as QPX writes it: a list of `{accession}` structs, null
    /// for an empty row.
    fn accession_lists(rows: &[&[&str]]) -> ArrayRef {
        let fields = Fields::from(vec![Field::new("accession", DataType::Utf8, true)]);
        let mut builder = ListBuilder::new(StructBuilder::new(
            fields,
            vec![Box::new(StringBuilder::new())],
        ));
        for accessions in rows {
            for accession in *accessions {
                builder
                    .values()
                    .field_builder::<StringBuilder>(0)
                    .unwrap()
                    .append_value(accession);
                builder.values().append(true);
            }
            builder.append(!accessions.is_empty());
        }
        Arc::new(builder.finish())
    }

    fn feature(sequence: &str, accessions: &[&str], unique: Option<bool>) -> QpxFeatureRecord {
        QpxFeatureRecord {
            sequence: sequence.to_owned(),
            protein_accessions: accessions.iter().map(|a| (*a).to_owned()).collect(),
            unique,
            ..QpxFeatureRecord::default()
        }
    }

    /// A feature file with `footer` whose rows list `groups`, with a pepmap
    /// beside it when given.
    fn dataset_with(
        footer: FooterEntries<'_>,
        groups: &[&[&str]],
        pepmap: Option<PepmapRows<'_>>,
    ) -> (tempfile::TempDir, PathBuf) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("ds.feature.parquet");
        let sequences: ArrayRef = Arc::new(StringArray::from(vec!["SEQ"; groups.len()]));
        write(
            &path,
            vec![
                ("sequence", sequences),
                ("pg_accessions", accession_lists(groups)),
            ],
            footer,
        );
        if let Some(rows) = pepmap {
            let sequences: ArrayRef = Arc::new(StringArray::from(
                rows.iter().map(|(s, _)| *s).collect::<Vec<_>>(),
            ));
            let accessions = accession_lists(&rows.iter().map(|(_, a)| *a).collect::<Vec<_>>());
            // Columns in another order than QPX writes them.
            write(
                &dir.path().join("ds.pepmap.parquet"),
                vec![("pg_accessions", accessions), ("sequence", sequences)],
                footer,
            );
        }
        (dir, path)
    }

    /// Groups {A, B} and {C}.
    fn dataset(
        footer: FooterEntries<'_>,
        pepmap: Option<PepmapRows<'_>>,
    ) -> (tempfile::TempDir, PathBuf) {
        dataset_with(footer, &[&["A", "B"], &["C"]], pepmap)
    }

    /// The decisions for the feature file at `path`.
    fn open(path: &Path) -> (GroupSpecificPeptides, ProteinGroupOrders) {
        (
            GroupSpecificPeptides::from_path(path).unwrap(),
            ProteinGroupOrders::from_path(path).unwrap(),
        )
    }

    /// The decision on a `unique = false` feature of group {A, B} and the
    /// `unique` it leaves.
    fn decide(path: &Path, sequence: &str) -> (GroupSpecificity, Option<bool>) {
        let (peptides, groups) = open(path);
        let mut feature = feature(sequence, &["A", "B"], Some(false));
        (peptides.classify(&mut feature, &groups), feature.unique)
    }

    #[test]
    fn files_whose_unique_is_not_one_protein_keep_it() {
        let stamps = [
            stamp("1.2", "1.3.0", "maxquant"),
            stamp("1.1", "1.1.3", "openms-consensus"),
            stamp("1.1", "1.1.4.dev2", "openms-consensus"),
        ];
        for footer in stamps.iter().map(|stamp| &stamp[..]).chain([&[][..]]) {
            let (_dir, path) = dataset(footer, None);
            assert!(!open(&path).0.applies(), "{footer:?}");
            assert_eq!(
                decide(&path, "SEQ"),
                (GroupSpecificity::Unchanged, Some(false))
            );
        }
    }

    #[test]
    fn openms_consensus_files_mark_one_protein_groups_from_qpx_1_1_4() {
        for writer in ["1.1.4", "1.3.0+local.f14df52f"] {
            let (_dir, path) = dataset(&stamp("1.1", writer, "openms-consensus"), None);
            assert_eq!(
                decide(&path, "SEQ"),
                (GroupSpecificity::WithoutPepmap, Some(true)),
                "{writer}"
            );
        }
    }

    #[test]
    fn without_a_mapping_only_converters_without_a_pepmap_let_the_group_decide() {
        for creator in WITHOUT_PEPMAP {
            let (_dir, path) = dataset(&footer(creator), None);
            assert_eq!(
                decide(&path, "SEQ"),
                (GroupSpecificity::WithoutPepmap, Some(true)),
                "{creator}"
            );
        }
        for creator in [
            "maxquant",
            "diann",
            "fragpipe",
            "proteome_discoverer",
            "qpx",
        ] {
            let (_dir, path) = dataset(&footer(creator), None);
            assert_eq!(
                decide(&path, "SEQ"),
                (GroupSpecificity::NoMapping, Some(false)),
                "{creator}"
            );
        }
    }

    #[test]
    fn only_unique_false_features_of_several_proteins_are_decided() {
        let (_dir, path) = dataset(&footer("openms-consensus"), None);
        let (peptides, groups) = open(&path);
        for (accessions, unique) in [
            (&["A"][..], Some(false)),
            (&["A", " A"][..], Some(false)),
            (&["A", ""][..], Some(false)),
            (&["A", "B"][..], None),
            (&["A", "B"][..], Some(true)),
        ] {
            let mut kept = feature("SEQ", accessions, unique);
            assert_eq!(
                peptides.classify(&mut kept, &groups),
                GroupSpecificity::Unchanged,
                "{accessions:?}"
            );
            assert_eq!(kept.unique, unique);
        }
    }

    #[test]
    fn the_pepmap_tells_group_specific_from_shared_peptides() {
        let pepmap: PepmapRows<'_> = &[
            ("INGROUP", &["B", "A"]),
            // X is in no list of the file, so in no other group.
            ("UNGROUPED", &["A", "X"]),
            ("SHARED", &["A"]),
            ("SHARED", &["C"]),
            ("OTHER", &["C"]),
            ("ELSEWHERE", &["X"]),
            ("UNMAPPED", &[]),
        ];
        let (_dir, path) = dataset(&footer("maxquant"), Some(pepmap));
        assert!(open(&path).0.pepmap_path().is_some());
        for (sequence, expected, unique) in [
            ("INGROUP", GroupSpecificity::ByPepmap, true),
            ("UNGROUPED", GroupSpecificity::ByPepmap, true),
            ("SHARED", GroupSpecificity::Shared, false),
            ("OTHER", GroupSpecificity::Shared, false),
            ("ELSEWHERE", GroupSpecificity::NoMapping, false),
            ("UNMAPPED", GroupSpecificity::NoMapping, false),
            ("ABSENT", GroupSpecificity::NoMapping, false),
        ] {
            assert_eq!(
                decide(&path, sequence),
                (expected, Some(unique)),
                "{sequence}"
            );
        }
    }

    #[test]
    fn a_pepmap_decides_before_the_converter_does() {
        let pepmap: PepmapRows<'_> = &[("OTHER", &["C"]), ("ELSEWHERE", &["X"])];
        let (_dir, path) = dataset(&footer("openms-consensus"), Some(pepmap));
        for (sequence, expected, unique) in [
            ("OTHER", GroupSpecificity::Shared, false),
            ("ELSEWHERE", GroupSpecificity::WithoutPepmap, true),
            ("ABSENT", GroupSpecificity::WithoutPepmap, true),
        ] {
            assert_eq!(
                decide(&path, sequence),
                (expected, Some(unique)),
                "{sequence}"
            );
        }
    }

    #[test]
    fn a_member_another_group_lists_is_in_another_group() {
        // DIA-NN without protein inference reports `A` and `A;B`.
        let groups: &[&[&str]] = &[&["A", "B"], &["A"]];
        let (_dir, path) = dataset_with(&footer("openms-consensus"), groups, None);
        assert_eq!(
            decide(&path, "SEQ"),
            (GroupSpecificity::NotOneGroup, Some(false))
        );
        let pepmap: PepmapRows<'_> = &[("BOTH", &["A", "B"]), ("ONLY_B", &["B"])];
        let (_dir, path) = dataset_with(&footer("diann"), groups, Some(pepmap));
        assert_eq!(
            decide(&path, "BOTH"),
            (GroupSpecificity::Shared, Some(false))
        );
        assert_eq!(
            decide(&path, "ONLY_B"),
            (GroupSpecificity::ByPepmap, Some(true))
        );
    }

    #[test]
    fn a_pepmap_without_protein_accessions_maps_no_peptide() {
        let (dir, path) = dataset(&footer("maxquant"), None);
        let sequences: ArrayRef = Arc::new(StringArray::from(vec!["SEQ"]));
        write(
            &dir.path().join("ds.pepmap.parquet"),
            vec![("sequence", sequences)],
            &footer("maxquant"),
        );
        assert!(open(&path).0.pepmap_path().is_some());
        assert_eq!(
            decide(&path, "SEQ"),
            (GroupSpecificity::NoMapping, Some(false))
        );
    }

    #[test]
    fn only_a_feature_file_name_has_a_sibling_pepmap() {
        let dir = tempfile::tempdir().unwrap();
        for name in ["pepmap.parquet", "x.pepmap.parquet", "xpepmap.parquet"] {
            File::create(dir.path().join(name)).unwrap();
        }
        assert_eq!(
            sibling_pepmap(&dir.path().join("feature.parquet")),
            Some(dir.path().join("pepmap.parquet"))
        );
        assert_eq!(
            sibling_pepmap(&dir.path().join("x.feature.parquet")),
            Some(dir.path().join("x.pepmap.parquet"))
        );
        assert_eq!(sibling_pepmap(&dir.path().join("xfeature.parquet")), None);
        assert_eq!(sibling_pepmap(&dir.path().join("y.feature.parquet")), None);
    }

    #[test]
    fn qpx_versions_parse() {
        assert_eq!(parse_spec_version("1.4"), Some((1, 4)));
        assert_eq!(parse_spec_version("2"), Some((2, 0)));
        assert_eq!(parse_spec_version("v1.4"), None);
        assert_eq!(parse_package_version("1.1.4"), Some((1, 1, 4, true)));
        assert_eq!(
            parse_package_version("1.3.0+local.f14df52f"),
            Some((1, 3, 0, true))
        );
        assert_eq!(
            parse_package_version("1.1.4.dev2+g1a2b3c4"),
            Some((1, 1, 4, false))
        );
        assert_eq!(parse_package_version("1.1.4rc1"), Some((1, 1, 4, false)));
        assert_eq!(parse_package_version("1.4"), None);
    }
}
