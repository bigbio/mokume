use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow::array::{Array, ArrayRef, ListArray, StringArray, StructArray};
use arrow::buffer::{OffsetBuffer, ScalarBuffer};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use parquet::arrow::ArrowWriter;

use mokume_core::{QuantMethod, TmtConfig, TmtRowMerge};
use mokume_io::{QpxFeatureRecord, ScanMeasures, SdrfLookupCache, SdrfRawTable, SdrfTable};

use super::{TmtPlexes, TmtRowProcessor};
use crate::aggregation::FeatureAggregation;
use crate::plex::derive_sample_plexes;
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
            measures: ScanMeasures::default(),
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
fn ratio_pairs_the_channels_of_one_peptidoform() -> Result<(), Box<dyn std::error::Error>> {
    let text = concat!(
        "source name\tcomment[data file]\tcomment[label]\n",
        "ref\trun1.raw\tTMT126\n",
        "case\trun1.raw\tTMT127N\n",
    );
    // The reference has only the unmodified peptide at charge 2 and the case only
    // the oxidized one, or only charge 3, so MPEPTIDEK has no ratio and SEQUENCEK
    // alone gives log2 2.
    for (peptidoform, charge) in [("M[UNIMOD:35]PEPTIDEK", 2), ("MPEPTIDEK", 3)] {
        let mut rows = vec![
            row("MPEPTIDEK", &[("TMT126", 10.0), ("TMT127N", 0.0)]),
            row(peptidoform, &[("TMT126", 0.0), ("TMT127N", 40.0)]),
            row("SEQUENCEK", &[("TMT126", 100.0), ("TMT127N", 200.0)]),
        ];
        for channel in &mut rows[1] {
            channel.sequence = "MPEPTIDEK".to_owned();
            channel.charge = charge;
        }
        assert_eq!(
            best_row_ratios(text, None, rows)?,
            HashMap::from([(("P1".to_owned(), "case".to_owned()), 1.0)]),
            "{peptidoform} at charge {charge}"
        );
    }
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

fn assert_ratios(actual: &NamedRatios, expected: &[(&str, f64)]) {
    assert_eq!(actual.len(), expected.len(), "{actual:?}");
    for (sample, ratio) in expected {
        let value = actual[&("P2".to_owned(), (*sample).to_owned())];
        assert!(
            (value - ratio).abs() < 1e-12,
            "{sample}: {value} != {ratio}"
        );
    }
}

#[test]
fn ratio_best_row_finds_the_data_file_of_an_aliased_run() -> Result<(), Box<dyn std::error::Error>>
{
    for alias in ["comment[file uri]", "assay name"] {
        let text = format!(
            "source name\tcomment[data file]\t{alias}\tcomment[label]\tcomment[fraction identifier]\n\
             ref\tdata1.raw\tr1.raw\tTMT126\t1\n\
             case\tdata1.raw\tr1.raw\tTMT127N\t1\n\
             ref\tdata2.raw\tr2.raw\tTMT126\t2\n\
             case\tdata2.raw\tr2.raw\tTMT127N\t2\n"
        );
        let rows = vec![
            paired_row("r1", [10.0, 100.0]),
            paired_row("r2", [20.0, 10.0]),
        ];
        assert_ratios(
            &best_row_ratios(&text, None, rows)?,
            &[("case", 10f64.log2())],
        );
    }
    Ok(())
}

#[test]
fn ratio_best_row_keeps_a_file_spanning_plexes_apart_from_a_plex_named_like_them()
-> Result<(), Box<dyn std::error::Error>> {
    let text = concat!(
        "source name\tcomment[data file]\tcomment[label]\tcomment[plex]\n",
        "ref\tmix.raw\tTMT126\ta\n",
        "case_a\tmix.raw\tTMT127N\ta\n",
        "ref\tmix.raw\tTMT128N\tb\n",
        "case_b\tmix.raw\tTMT129N\tb\n",
        "ref\tsolo.raw\tTMT126\ta + b\n",
        "case_ab\tsolo.raw\tTMT127N\ta + b\n",
    );
    let mut mix = row(
        "PEPTIDEK",
        &[
            ("TMT126", 10.0),
            ("TMT127N", 20.0),
            ("TMT128N", 10.0),
            ("TMT129N", 30.0),
        ],
    );
    for channel in &mut mix {
        channel.run_file_name = "mix".to_owned();
        channel.protein_accessions = vec!["P2".to_owned()];
    }
    let rows = vec![mix, paired_row("solo", [10.0, 230.0])];
    assert_ratios(
        &best_row_ratios(text, Some("comment[plex]"), rows)?,
        &[
            ("case_a", 1.0),
            ("case_b", 3f64.log2()),
            ("case_ab", 23f64.log2()),
        ],
    );
    Ok(())
}

#[test]
fn ratio_best_row_takes_every_plex_of_a_data_file_written_in_another_case()
-> Result<(), Box<dyn std::error::Error>> {
    let text = concat!(
        "source name\tcomment[data file]\tcomment[label]\tcomment[plex]\n",
        "ref\tr1.raw\tTMT126\tA\n",
        "case_a\tr1.raw\tTMT127N\tA\n",
        "ref\tr1.RAW\tTMT128N\tB\n",
        "case_b\tr1.RAW\tTMT129N\tB\n",
        "ref\tr2.raw\tTMT126\tA\n",
        "case_a\tr2.raw\tTMT127N\tA\n",
        "ref\tr2.raw\tTMT128N\tB\n",
        "case_b\tr2.raw\tTMT129N\tB\n",
    );
    let rows = [
        ("r1", vec![("TMT126", 10.0), ("TMT127N", 100.0)]),
        (
            "r2",
            vec![
                ("TMT126", 100.0),
                ("TMT127N", 200.0),
                ("TMT128N", 100.0),
                ("TMT129N", 400.0),
            ],
        ),
    ]
    .map(|(file, channels)| {
        let mut row = row("PEPTIDEK", &channels);
        for channel in &mut row {
            channel.run_file_name = file.to_owned();
            channel.protein_accessions = vec!["P2".to_owned()];
        }
        row
    });
    let ratios = best_row_ratios(text, Some("comment[plex]"), rows.to_vec())?;
    assert_ratios(&ratios, &[("case_a", 1.0), ("case_b", 2.0)]);
    Ok(())
}

/// A QPX run view of two-channel runs: run name, the samples of TMT126 and
/// TMT127N, and the fraction.
fn write_run_view(
    path: &Path,
    runs: &[(&str, [&str; 2], &str)],
) -> Result<(), Box<dyn std::error::Error>> {
    let strings = |values: Vec<&str>| Arc::new(StringArray::from(values)) as ArrayRef;
    let samples = StructArray::from(vec![
        (
            Arc::new(Field::new("sample_accession", DataType::Utf8, false)),
            strings(runs.iter().flat_map(|(_, samples, _)| *samples).collect()),
        ),
        (
            Arc::new(Field::new("label", DataType::Utf8, false)),
            strings(runs.iter().flat_map(|_| ["TMT126", "TMT127N"]).collect()),
        ),
    ]);
    let offsets = (0..=runs.len())
        .map(|run| i32::try_from(run * 2))
        .collect::<Result<Vec<_>, _>>()?;
    let samples = ListArray::new(
        Arc::new(Field::new("item", samples.data_type().clone(), true)),
        OffsetBuffer::new(ScalarBuffer::from(offsets)),
        Arc::new(samples),
        None,
    );
    let schema = Schema::new(vec![
        Field::new("run_file_name", DataType::Utf8, false),
        Field::new("samples", samples.data_type().clone(), true),
        Field::new("fraction", DataType::Utf8, true),
    ]);
    let batch = RecordBatch::try_new(
        Arc::new(schema),
        vec![
            strings(runs.iter().map(|(run, _, _)| *run).collect()),
            Arc::new(samples),
            strings(runs.iter().map(|(_, _, fraction)| *fraction).collect()),
        ],
    )?;
    let mut writer = ArrowWriter::try_new(File::create(path)?, batch.schema(), None)?;
    writer.write(&batch)?;
    writer.close()?;
    Ok(())
}

#[test]
fn best_row_keeps_run_view_runs_that_differ_in_case_apart() -> Result<(), Box<dyn std::error::Error>>
{
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("dataset.run.parquet");
    write_run_view(
        &path,
        &[
            ("mix", ["A", "X"], "1"),
            ("MIX", ["B", "Y"], "1"),
            ("mix2", ["A", "X"], "2"),
        ],
    )?;
    let sdrf = SdrfTable::from_run_path(&path)?;
    let plexes = TmtPlexes::BySample(derive_sample_plexes(&sdrf, None, None)?.0);
    let config = TmtConfig {
        row_merge: TmtRowMerge::BestRow,
        ..TmtConfig::default()
    };
    let mut processor = TmtRowProcessor::new(&config, plexes, None)?;
    let rows = [("mix", 110.0), ("MIX", 70.0), ("mix2", 2.0)].map(|(run, sum)| {
        let mut row = row("PEPTIDEK", &[("TMT126", sum / 2.0), ("TMT127N", sum / 2.0)]);
        for channel in &mut row {
            channel.run_file_name = run.to_owned();
        }
        row
    });
    for row in &rows {
        processor.observe(row.clone(), Some(&sdrf));
    }
    processor.finish_prepass();
    let kept = rows.map(|row| !processor.process(row, Some(&sdrf)).is_empty());
    assert_eq!(kept, [true, true, false]);
    Ok(())
}
