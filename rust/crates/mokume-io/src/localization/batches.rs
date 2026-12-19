//! Projected reading of the parquet files that `features2sites` localizes from.

use std::fs::File;
use std::path::Path;

use arrow::record_batch::RecordBatch;
use mokume_core::{MokumeError, Result};
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

use crate::DEFAULT_QPX_BATCH_SIZE;

use super::invalid_input;

/// The batches of the named columns of a parquet file; absent columns are left out.
pub(super) fn projected_batches<'a>(
    path: &'a Path,
    columns: &[&str],
    what: &'a str,
) -> Result<impl Iterator<Item = Result<RecordBatch>> + 'a> {
    if !path.exists() {
        return Err(MokumeError::MissingInput {
            path: path.to_path_buf(),
        });
    }
    let file = File::open(path).map_err(|source| MokumeError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file).map_err(|source| {
        invalid_input(format!(
            "failed to open {what} parquet `{}`: {source}",
            path.display()
        ))
    })?;
    let roots = builder
        .schema()
        .fields()
        .iter()
        .enumerate()
        .filter_map(|(index, field)| columns.contains(&field.name().as_str()).then_some(index))
        .collect::<Vec<_>>();
    let projection = ProjectionMask::roots(builder.parquet_schema(), roots);
    let batches = builder
        .with_projection(projection)
        .with_batch_size(DEFAULT_QPX_BATCH_SIZE)
        .build()
        .map_err(|source| {
            invalid_input(format!(
                "failed to build {what} reader `{}`: {source}",
                path.display()
            ))
        })?;
    Ok(batches.map(move |batch| {
        batch.map_err(|source| {
            invalid_input(format!(
                "failed to read {what} batch `{}`: {source}",
                path.display()
            ))
        })
    }))
}
