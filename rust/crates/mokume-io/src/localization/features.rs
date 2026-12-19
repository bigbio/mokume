//! Anchor proteins and PSM links of the features in the QPX feature parquet, for
//! PSM files that carry neither (QPX PSMs have no `anchor_protein`, and
//! `feature_id` is optional).

use std::collections::HashMap;
use std::path::Path;

use arrow::array::Array;
use arrow::record_batch::RecordBatch;
use mokume_core::Result;

use crate::psm::optional_i64;
use crate::qpx::{feature_id_value, list_row_values, optional_string_value};

use super::batches::projected_batches;
use super::invalid_input;

const COLUMNS: &[&str] = &["feature_id", "anchor_protein", "psm_ids"];

/// The anchor protein of each feature and the feature of each PSM a feature lists.
#[derive(Default)]
pub(super) struct FeatureIndex {
    /// Features with an `anchor_protein`; the first row of a repeated `feature_id` wins.
    pub(super) anchors: HashMap<i64, String>,
    /// The feature of each PSM in `psm_ids`, or `None` when no feature lists a PSM (the
    /// column is absent, or empty as OpenMS writes it).
    pub(super) psm_features: Option<HashMap<i64, i64>>,
}

impl FeatureIndex {
    pub(super) fn read(path: &Path) -> Result<Self> {
        let mut index = Self::default();
        for batch in projected_batches(path, COLUMNS, "QPX feature")? {
            index.read_batch(path, &batch?)?;
        }
        index.psm_features = index.psm_features.filter(|links| !links.is_empty());
        Ok(index)
    }

    fn read_batch(&mut self, path: &Path, batch: &RecordBatch) -> Result<()> {
        let column = |name: &str| {
            batch
                .column_by_name(name)
                .map(|column| column.as_ref())
                .ok_or_else(|| {
                    invalid_input(format!(
                        "QPX feature parquet `{}` has no `{name}` column, needed for PSMs without an anchor protein or a feature_id",
                        path.display()
                    ))
                })
        };
        let feature_ids = column("feature_id")?;
        let anchors = column("anchor_protein")?;
        let psm_ids = batch
            .column_by_name("psm_ids")
            .map(|column| column.as_ref());
        let mut links = psm_ids.map(|_| self.psm_features.get_or_insert_default());
        for row in 0..batch.num_rows() {
            // Read as the feature stream reads it, which then reports unreadable ids.
            let Some(feature_id) = feature_id_value(feature_ids, row) else {
                continue;
            };
            if let Some(anchor) = optional_string_value(anchors, row, "anchor_protein")? {
                self.anchors.entry(feature_id).or_insert(anchor);
            }
            let (Some(column), Some(links)) = (psm_ids, links.as_deref_mut()) else {
                continue;
            };
            let Some(values) = list_row_values(column, row, "psm_ids")? else {
                continue;
            };
            for index in 0..values.len() {
                if let Some(psm_id) = optional_i64(values.as_ref(), index, "psm_ids")? {
                    links.entry(psm_id).or_insert(feature_id);
                }
            }
        }
        Ok(())
    }
}
