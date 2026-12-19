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
        (&["C"][..], Some(false)),
        (&["C", " C"][..], Some(false)),
        (&["C", ""][..], Some(false)),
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
fn is_group_unique_decides_before_the_pepmap() {
    let pepmap: PepmapRows<'_> = &[("INGROUP", &["A"]), ("OTHER", &["C"])];
    let (_dir, path) = dataset(&stamp("1.5", "1.5.0", "maxquant"), Some(pepmap));
    let (peptides, groups) = open(&path);
    for (sequence, group_unique, expected, unique) in [
        ("INGROUP", Some(false), GroupSpecificity::Shared, false),
        ("OTHER", Some(true), GroupSpecificity::ByColumn, true),
        ("INGROUP", None, GroupSpecificity::ByPepmap, true),
        ("OTHER", None, GroupSpecificity::Shared, false),
    ] {
        let mut feature = feature(sequence, &["A", "B"], Some(false));
        feature.is_group_unique = group_unique;
        assert_eq!(
            (peptides.classify(&mut feature, &groups), feature.unique),
            (expected, Some(unique)),
            "{sequence} {group_unique:?}"
        );
    }
    // The column decides a one-protein group and a null `unique` too.
    for (unique, group_unique, expected) in [
        (Some(false), true, GroupSpecificity::ByColumn),
        (Some(true), true, GroupSpecificity::Unchanged),
        (None, true, GroupSpecificity::ByColumn),
        (None, false, GroupSpecificity::Shared),
    ] {
        let mut feature = feature("OTHER", &["C"], unique);
        feature.is_group_unique = Some(group_unique);
        assert_eq!(
            (peptides.classify(&mut feature, &groups), feature.unique),
            (expected, Some(group_unique)),
            "{unique:?} {group_unique}"
        );
    }
}

#[test]
fn the_pepmap_decides_a_one_protein_group() {
    // DIA-NN reports group `C` for a peptide it also maps to `D`, in no group.
    let pepmap: PepmapRows<'_> = &[("UNLISTED", &["C", "D"]), ("OTHER", &["C", "A"])];
    let (_dir, path) = dataset(&footer("diann"), Some(pepmap));
    let (peptides, groups) = open(&path);
    for (sequence, expected, unique) in [
        ("UNLISTED", GroupSpecificity::ByPepmap, Some(true)),
        ("OTHER", GroupSpecificity::Shared, Some(false)),
        ("UNMAPPED", GroupSpecificity::Unchanged, Some(false)),
    ] {
        let mut feature = feature(sequence, &["C"], Some(false));
        assert_eq!(
            (peptides.classify(&mut feature, &groups), feature.unique),
            (expected, unique),
            "{sequence}"
        );
    }
    // Without a pepmap, `unique = false` of a one-protein group stays.
    let (_dir, path) = dataset(&footer("openms-consensus"), None);
    let (peptides, groups) = open(&path);
    let mut feature = feature("SEQ", &["C"], Some(false));
    assert_eq!(
        (peptides.classify(&mut feature, &groups), feature.unique),
        (GroupSpecificity::Unchanged, Some(false))
    );
}

#[test]
fn a_row_in_no_listed_group_is_shared() {
    // MaxQuant evidence without a group: the reader takes the anchor protein
    // as the group. `P9` is listed only with other proteins, `P7` nowhere.
    let lists: &[&[&str]] = &[&["P9", "P8"], &["P9", "P6"], &["P4"]];
    let pepmap: PepmapRows<'_> = &[("P9", &["P9"]), ("P7", &["P7"]), ("P4", &["P4"])];
    let (_dir, path) = dataset_with(&footer("maxquant"), lists, Some(pepmap));
    let (peptides, groups) = open(&path);
    for group in ["P9", "P7"] {
        for unique in [None, Some(false), Some(true)] {
            for group_unique in [None, Some(true)] {
                let mut feature = feature(group, &[group], unique);
                feature.is_group_unique = group_unique;
                assert_eq!(
                    (peptides.classify(&mut feature, &groups), feature.unique),
                    (GroupSpecificity::Shared, Some(false)),
                    "{group} {unique:?} {group_unique:?}"
                );
            }
        }
    }
    // The group the file lists alone keeps the other rules.
    for (unique, expected) in [
        (None, (GroupSpecificity::Unchanged, None)),
        (Some(false), (GroupSpecificity::ByPepmap, Some(true))),
    ] {
        let mut feature = feature("P4", &["P4"], unique);
        assert_eq!(
            (peptides.classify(&mut feature, &groups), feature.unique),
            expected
        );
    }
}

#[test]
fn a_file_that_lists_no_group_keeps_its_rows() {
    let pepmap: PepmapRows<'_> = &[("P7", &["P7"]), ("P7P6", &["P7", "P6"])];
    let (_dir, path) = dataset_with(&footer("maxquant"), &[], Some(pepmap));
    let (peptides, groups) = open(&path);
    for sequence in ["P7", "P7P6"] {
        for unique in [None, Some(false), Some(true)] {
            let mut feature = feature(sequence, &["P7"], unique);
            assert_eq!(
                (peptides.classify(&mut feature, &groups), feature.unique),
                (GroupSpecificity::Unchanged, unique),
                "{sequence} {unique:?}"
            );
        }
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
        sibling_pepmap(&dir.path().join("feature.parquet"), false),
        Some(dir.path().join("pepmap.parquet"))
    );
    assert_eq!(
        sibling_pepmap(&dir.path().join("x.feature.parquet"), false),
        Some(dir.path().join("x.pepmap.parquet"))
    );
    for name in ["xfeature.parquet", "y.feature.parquet"] {
        assert_eq!(
            sibling_pepmap(&dir.path().join(name), false),
            None,
            "{name}"
        );
    }
}

#[test]
fn a_part_of_a_merged_view_falls_back_to_its_pepmap() {
    let dir = tempfile::tempdir().unwrap();
    for name in [
        "merged.pepmap.parquet",
        "own.pepmap.parquet",
        "own-2.pepmap.parquet",
    ] {
        File::create(dir.path().join(name)).unwrap();
    }
    let pepmap = |feature: &str| sibling_pepmap(&dir.path().join(feature), true);
    let merged = Some(dir.path().join("merged.pepmap.parquet"));
    assert_eq!(pepmap("merged-1.feature.parquet"), merged);
    // A dataset `qpxc merge` did not write keeps to its own prefix.
    assert_eq!(
        sibling_pepmap(&dir.path().join("merged-1.feature.parquet"), false),
        None
    );
    assert_eq!(pepmap("merged-12.feature.parquet"), merged);
    // A part's own pepmap comes first.
    assert_eq!(
        pepmap("own-2.feature.parquet"),
        Some(dir.path().join("own-2.pepmap.parquet"))
    );
    for name in [
        "merged-x.feature.parquet",
        "merged-.feature.parquet",
        "other-1.feature.parquet",
    ] {
        assert_eq!(pepmap(name), None, "{name}");
    }
}

#[test]
fn only_a_merged_view_has_the_pepmap_of_its_prefix() {
    let dir = tempfile::tempdir().unwrap();
    let sequences = || -> ArrayRef { Arc::new(StringArray::from(vec!["SEQ"])) };
    let footer = stamp("1.5", "1.5.0", "qpx");
    for prefix in ["merged", "other"] {
        write(
            &dir.path().join(format!("{prefix}.pepmap.parquet")),
            vec![
                ("sequence", sequences()),
                ("pg_accessions", accession_lists(&[&["A"]])),
            ],
            &footer,
        );
    }
    let mut columns = vec![
        ("sequence", sequences()),
        ("pg_accessions", accession_lists(&[&["A"]])),
    ];
    write(
        &dir.path().join("other-1.feature.parquet"),
        columns.clone(),
        &footer,
    );
    columns.push(("source_dataset", sequences()));
    write(
        &dir.path().join("merged-1.feature.parquet"),
        columns,
        &footer,
    );
    let pepmap = |feature: &str| {
        GroupSpecificPeptides::from_path(&dir.path().join(feature))
            .unwrap()
            .pepmap_path()
            .map(Path::to_path_buf)
    };
    assert_eq!(
        pepmap("merged-1.feature.parquet"),
        Some(dir.path().join("merged.pepmap.parquet"))
    );
    assert_eq!(pepmap("other-1.feature.parquet"), None);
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
