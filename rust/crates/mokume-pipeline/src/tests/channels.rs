use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id, Record};
use tracing::{Event, Metadata, Subscriber};

use super::*;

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

#[test]
fn a_skipped_channel_is_reported_once_per_command() -> Result<(), Box<dyn std::error::Error>> {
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
        let warnings = Warnings::default();
        tracing::subscriber::with_default(warnings.clone(), || run_features_to_proteins(&config))?;
        assert_eq!(
            warnings.0.load(Ordering::Relaxed),
            1,
            "best row: {best_row}"
        );
    }
    Ok(())
}
