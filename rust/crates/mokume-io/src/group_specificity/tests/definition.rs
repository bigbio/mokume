//! Which files have a `unique` that is true only for a peptide of a one-protein
//! group.

use super::*;

/// The footer of a file by `creator` whose `unique` follows the definition of
/// specification `definition`, rewritten by a QPX of specification 1.5.
fn rewritten<'a>(definition: &'a str, creator: &'a str) -> [(&'a str, &'a str); 4] {
    let [spec, writer, creator] = stamp("1.5", "1.5.0", creator);
    [spec, writer, creator, (UNIQUE_DEFINITION_KEY, definition)]
}

#[test]
fn files_whose_unique_is_not_one_protein_keep_it() {
    let stamps = [
        stamp("1.2", "1.3.0", "diann"),
        // An older file that QPX 1.4.0 rewrote.
        stamp("1.4", "1.4.0", "diann"),
        stamp("1.2", "1.3.0", "fragpipe"),
        stamp("1.2", "1.2.0", "maxquant"),
        stamp("1.1", "1.1.3", "openms-consensus"),
        stamp("1.1", "1.1.4.dev2", "openms-consensus"),
    ];
    let rewrite = rewritten("1.0", "diann");
    for footer in stamps
        .iter()
        .map(|stamp| &stamp[..])
        .chain([&rewrite[..], &[]])
    {
        let (_dir, path) = dataset(footer, None);
        assert!(!open(&path).0.applies(), "{footer:?}");
        assert_eq!(
            decide(&path, "SEQ"),
            (GroupSpecificity::Unchanged, Some(false))
        );
    }
}

#[test]
fn some_files_of_older_specifications_mark_one_protein_groups() {
    let stamps = [
        stamp("1.1", "1.1.0", "cdap"),
        stamp("1.0.2", "", "quantms"),
        stamp("1.1", "1.1.0", "quantms-msstats"),
        stamp("1.2", "1.3.0", "spectronaut"),
    ];
    let rewrite = rewritten("1.3", "quantms-msstats");
    for footer in stamps.iter().map(|stamp| &stamp[..]).chain([&rewrite[..]]) {
        let (_dir, path) = dataset(footer, None);
        assert_eq!(
            decide(&path, "SEQ"),
            (GroupSpecificity::WithoutPepmap, Some(true)),
            "{footer:?}"
        );
    }
    let pepmap: PepmapRows<'_> = &[("SEQ", &["A", "B"])];
    let (_dir, path) = dataset(&stamp("1.2", "1.3.0", "maxquant"), Some(pepmap));
    assert_eq!(
        decide(&path, "SEQ"),
        (GroupSpecificity::ByPepmap, Some(true))
    );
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
