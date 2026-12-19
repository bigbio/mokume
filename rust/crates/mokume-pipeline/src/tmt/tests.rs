use std::collections::HashMap;
use std::path::PathBuf;

use mokume_core::{QuantMethod, TmtConfig, TmtRowMerge};
use mokume_io::{QpxFeatureRecord, SdrfLookupCache, SdrfRawTable, SdrfTable};

use super::{TmtPlexes, TmtRowProcessor};
use crate::aggregation::FeatureAggregation;
use crate::state::FeatureToProteinState;
use crate::tests::shared::base_config;

fn row(peptidoform: &str, values: &[(&str, f64)]) -> Vec<QpxFeatureRecord> {
    values
        .iter()
        .enumerate()
        .map(|(index, (label, intensity))| QpxFeatureRecord {
            feature_id: None,
            sequence: peptidoform.to_owned(),
            peptidoform: peptidoform.to_owned(),
            charge: 2,
            run_file_name: "run1".to_owned(),
            sample_accession: None,
            protein_accessions: vec!["P1".to_owned()],
            anchor_protein: None,
            unique: Some(true),
            is_group_unique: None,
            is_decoy: Some(false),
            peptide_qvalue: None,
            pg_global_qvalue: None,
            selected_score: None,
            modifications: None,
            transferred: false,
            label: Some((*label).to_owned()),
            intensity: *intensity,
            row_start: index == 0,
        })
        .collect()
}

#[test]
fn best_row_keeps_only_the_highest_reporter_sum() -> mokume_core::Result<()> {
    let config = TmtConfig {
        row_merge: TmtRowMerge::BestRow,
        ..TmtConfig::default()
    };
    let mut processor = TmtRowProcessor::new(&config, TmtPlexes::BySample(HashMap::new()), None)?;
    let low = row("PEPTIDEK", &[("TMT126", 10.0), ("TMT127N", 90.0)]);
    let high = row("PEPTIDEK", &[("TMT126", 100.0), ("TMT127N", 50.0)]);
    processor.observe(low.clone(), None);
    processor.observe(high.clone(), None);
    processor.finish_prepass();
    assert!(processor.process(low, None).is_empty());
    let kept = processor.process(high, None);
    assert_eq!(
        kept.iter()
            .map(|record| record.intensity)
            .collect::<Vec<_>>(),
        vec![100.0, 50.0]
    );
    Ok(())
}

fn paired_row(file: &str, values: [f64; 2]) -> Vec<QpxFeatureRecord> {
    let mut row = row("PEPTIDEK", &[("TMT126", values[0]), ("TMT127N", values[1])]);
    for channel in &mut row {
        channel.run_file_name = file.to_owned();
        channel.protein_accessions = vec!["P2".to_owned()];
    }
    row
}

type NamedRatios = HashMap<(String, String), f64>;

fn best_row_ratios(
    text: &str,
    plex_column: Option<&str>,
    rows: Vec<Vec<QpxFeatureRecord>>,
) -> Result<NamedRatios, Box<dyn std::error::Error>> {
    let raw = SdrfRawTable::from_reader(text.as_bytes())?;
    let sdrf = SdrfTable::from_reader(text.as_bytes())?;
    let mut config = base_config(PathBuf::new());
    config.quantification = QuantMethod::Ratio;
    config.irs.reference_samples = Some(vec!["ref".to_owned()]);
    config.irs.plex_column = plex_column.map(ToOwned::to_owned);
    config.tmt.row_merge = TmtRowMerge::BestRow;
    let mut state = FeatureToProteinState::new(&config, Some(&sdrf), Some(&raw), None, false)?;
    let plexes =
        TmtPlexes::for_aggregation(&state.aggregation, Some(&sdrf), Some(&raw), plex_column)?;
    let mut processor = TmtRowProcessor::new(&config.tmt, plexes, None)?;
    for row in &rows {
        processor.observe(row.clone(), Some(&sdrf));
    }
    processor.finish_prepass();
    let mut lookups = SdrfLookupCache::new(&sdrf);
    for row in rows {
        for channel in processor.process(row, Some(&sdrf)) {
            state.ingest(&channel, Some(&mut lookups), config.filtering, None, None)?;
        }
    }
    let FeatureAggregation::Ratio(ratio) = state.aggregation else {
        unreachable!("test configured Ratio");
    };
    ratio
        .finalize()?
        .into_iter()
        .map(|(cell, value)| {
            let protein = state
                .proteins
                .resolve(cell.protein)
                .ok_or("unknown protein")?;
            let sample = state.samples.resolve(cell.sample).ok_or("unknown sample")?;
            Ok(((protein.to_owned(), sample.to_owned()), value))
        })
        .collect()
}

#[test]
fn ratio_best_row_supports_a_shared_reference_with_explicit_plexes()
-> Result<(), Box<dyn std::error::Error>> {
    let text = concat!(
        "source name\tcomment[data file]\tcomment[label]\tcomment[plex]\n",
        "ref\ta.raw\tTMT126\tA\n",
        "case_a\ta.raw\tTMT127N\tA\n",
        "ref\tb.raw\tTMT126\tB\n",
        "case_b\tb.raw\tTMT127N\tB\n",
    );
    let rows = vec![
        paired_row("a", [100.0, 400.0]),
        paired_row("b", [200.0, 100.0]),
    ];
    assert_eq!(
        best_row_ratios(text, Some("comment[plex]"), rows)?,
        HashMap::from([
            (("P2".to_owned(), "case_a".to_owned()), 2.0),
            (("P2".to_owned(), "case_b".to_owned()), -1.0),
        ])
    );
    Ok(())
}

#[test]
fn ratio_best_row_compares_a_file_spanning_plexes_with_files_of_the_same_plexes()
-> Result<(), Box<dyn std::error::Error>> {
    let text = concat!(
        "source name\tcomment[data file]\tcomment[label]\tcomment[plex]\n",
        "ref\tmix.raw\tTMT126\tA\n",
        "case_a\tmix.raw\tTMT127N\tA\n",
        "ref\tmix.raw\tTMT128N\tB\n",
        "case_b\tmix.raw\tTMT129N\tB\n",
        "ref\tsolo.raw\tTMT126\tA\n",
        "case_a\tsolo.raw\tTMT127N\tA\n",
    );
    let mix = [
        ("TMT126", 10.0),
        ("TMT127N", 20.0),
        ("TMT128N", 20.0),
        ("TMT129N", 160.0),
    ];
    let solo = paired_row("solo", [100.0, 200.0]);
    let expected = HashMap::from([
        (("P2".to_owned(), "case_a".to_owned()), 1.0),
        (("P2".to_owned(), "case_b".to_owned()), 3.0),
    ]);
    for channels in [mix, [mix[3], mix[2], mix[1], mix[0]]] {
        let mut first = row("PEPTIDEK", &channels);
        for channel in &mut first {
            channel.run_file_name = "mix".to_owned();
            channel.protein_accessions = vec!["P2".to_owned()];
        }
        let rows = vec![first, solo.clone()];
        assert_eq!(
            best_row_ratios(text, Some("comment[plex]"), rows)?,
            expected
        );
    }
    Ok(())
}

#[test]
fn ratio_best_row_keeps_one_row_per_label_swap_plex() -> Result<(), Box<dyn std::error::Error>> {
    let text = concat!(
        "source name\tcomment[data file]\tcomment[label]\n",
        "ref\tfwd.raw\tTMT126\n",
        "case\tfwd.raw\tTMT127N\n",
        "case\trev.raw\tTMT126\n",
        "ref\trev.raw\tTMT127N\n",
    );
    let rows = vec![
        paired_row("fwd", [1.0, 128.0]),
        paired_row("fwd", [1.0, 256.0]),
        paired_row("rev", [65_536.0, 1.0]),
    ];
    assert_eq!(
        best_row_ratios(text, None, rows)?,
        HashMap::from([(("P2".to_owned(), "case".to_owned()), 12.0)])
    );
    Ok(())
}
