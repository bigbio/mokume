use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id, Record};
use tracing::{Event, Metadata, Subscriber};

use super::sites::Fixture;
use super::*;
use crate::features_to_peptides::run_features_to_peptides;
use mokume_core::{AggregationLevel, FeatureToPeptidesConfig, PreprocessingFilterConfig};

/// Counts the warnings about skipped channels.
#[derive(Clone, Default)]
struct Warnings(Arc<AtomicUsize>);

struct Message(String);

impl Visit for Message {
    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        if field.name() == "message" {
            self.0 = format!("{value:?}");
        }
    }
}

impl Subscriber for Warnings {
    fn enabled(&self, _: &Metadata<'_>) -> bool {
        true
    }

    fn new_span(&self, _: &Attributes<'_>) -> Id {
        Id::from_u64(1)
    }

    fn record(&self, _: &Id, _: &Record<'_>) {}

    fn record_follows_from(&self, _: &Id, _: &Id) {}

    fn event(&self, event: &Event<'_>) {
        let mut message = Message(String::new());
        event.record(&mut message);
        if message.0.starts_with("skipped a reporter channel") {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn enter(&self, _: &Id) {}

    fn exit(&self, _: &Id) {}
}

fn count_warnings(run: impl FnOnce() -> mokume_core::Result<()>) -> mokume_core::Result<usize> {
    let warnings = Warnings::default();
    tracing::subscriber::with_default(warnings.clone(), run)?;
    Ok(warnings.0.load(Ordering::Relaxed))
}

#[test]
fn features2proteins_reports_a_skipped_channel_once() -> Result<(), Box<dyn std::error::Error>> {
    let root = tempfile::tempdir()?;
    let (table, sdrf) = (root.path().join("plex.csv"), root.path().join("sdrf.tsv"));
    fs::write(
        &sdrf,
        concat!(
            "source name\tcomment[data file]\tcomment[label]\n",
            "A\tplex.raw\tTMT127N\n",
            "B\tplex.raw\tTMT127C\n",
        ),
    )?;
    fs::write(
        &table,
        concat!(
            "ProteinName,PeptideSequence,PrecursorCharge,Run,Channel,Intensity\n",
            "P1,PEPTIDEAK,2,plex.raw,TMT126,5\n",
            "P1,PEPTIDEAK,2,plex.raw,TMT127N,100\n",
            "P1,PEPTIDEAK,2,plex.raw,TMT127C,200\n",
        ),
    )?;
    for best_row in [false, true] {
        let mut config = base_config(table.clone());
        config.input.msstats = config.input.parquet.take();
        config.input.sdrf = Some(sdrf.clone());
        config.output.protein_matrix = root.path().join("protein.csv");
        config.filtering.min_unique_peptides = 0;
        config.normalization.sample_method = "globalmedian".to_owned();
        if best_row {
            config.tmt.row_merge = mokume_core::TmtRowMerge::BestRow;
        }
        let warnings = count_warnings(|| run_features_to_proteins(&config))?;
        assert_eq!(warnings, 1, "best row: {best_row}");
    }
    Ok(())
}

/// The sample medians, the run filters and the intensity filters each read the
/// file before the export does.
#[test]
fn features2peptides_reports_a_skipped_channel_once() -> Result<(), Box<dyn std::error::Error>> {
    let fixture = Fixture::new()?;
    fs::write(
        &fixture.sdrf,
        concat!(
            "source name\tcomment[data file]\tcomment[label]\n",
            "S1\tplex1.raw\tTMT127N\n",
            "S2\tplex1.raw\tTMT127C\n",
            "S3\tplex2.raw\tTMT127N\n",
            "S4\tplex2.raw\tTMT127C\n",
        ),
    )?;
    let base = base_config(fixture.parquet.clone());
    let mut filters = PreprocessingFilterConfig::default();
    filters.run_qc.min_identified_features = 1;
    filters.intensity.quantile_lower = 0.01;
    let config = FeatureToPeptidesConfig {
        input: InputConfig {
            sdrf: Some(fixture.sdrf.clone()),
            ..base.input
        },
        output: fixture.directory.path().join("peptides.csv"),
        filtering: base.filtering,
        remove_ids: None,
        remove_low_frequency_peptides: false,
        keep_shared_peptides: false,
        skip_normalization: false,
        run_normalization: "median".to_owned(),
        sample_normalization: "globalmedian".to_owned(),
        log2: false,
        save_parquet: false,
        aggregation_level: AggregationLevel::Sample,
        filter_pipeline: Some(filters),
        irs: None,
    };
    assert_eq!(count_warnings(|| run_features_to_peptides(&config))?, 1);
    Ok(())
}
