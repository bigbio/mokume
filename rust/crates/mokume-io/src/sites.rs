//! Writer for the `features2sites` long table of site log2 ratios.

use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use arrow::array::{ArrayRef, Float64Array, Int64Array, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use mokume_core::{MokumeError, Result};
use parquet::arrow::ArrowWriter;

use crate::PendingOutput;

/// Columns of the site table, in output order.
pub const SITE_COLUMNS: [&str; 9] = [
    "site_id",
    "protein",
    "residue",
    "position",
    "modification",
    "multiplicity",
    "sample",
    "log2_ratio",
    "n_features",
];

/// One site in one sample.
#[derive(Debug, Clone, PartialEq)]
pub struct SiteRow {
    /// `<protein>_<residue><position>_<modification>_<multiplicity>`.
    pub site_id: String,
    pub protein: String,
    pub residue: char,
    /// 1-based position in the protein sequence.
    pub position: u32,
    pub modification: String,
    pub multiplicity: u8,
    pub sample: String,
    pub log2_ratio: f64,
    /// Precursors (peptidoform and charge) whose ratios the site ratio is the median of.
    pub n_features: usize,
}

/// Write `rows` as one parquet file with the columns of [`SITE_COLUMNS`].
pub fn write_site_parquet(path: &Path, rows: &[SiteRow]) -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new(SITE_COLUMNS[0], DataType::Utf8, false),
        Field::new(SITE_COLUMNS[1], DataType::Utf8, false),
        Field::new(SITE_COLUMNS[2], DataType::Utf8, false),
        Field::new(SITE_COLUMNS[3], DataType::Int64, false),
        Field::new(SITE_COLUMNS[4], DataType::Utf8, false),
        Field::new(SITE_COLUMNS[5], DataType::Int64, false),
        Field::new(SITE_COLUMNS[6], DataType::Utf8, false),
        Field::new(SITE_COLUMNS[7], DataType::Float64, false),
        Field::new(SITE_COLUMNS[8], DataType::Int64, false),
    ]));
    let batch = RecordBatch::try_new(schema.clone(), site_arrays(path, rows)?)
        .map_err(|source| parquet_error(path, &source.to_string()))?;
    let pending = PendingOutput::new(path)?;
    let file = File::create(pending.path()).map_err(|source| MokumeError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut writer = ArrowWriter::try_new(file, schema, None)
        .map_err(|source| parquet_error(path, &source.to_string()))?;
    writer
        .write(&batch)
        .map_err(|source| parquet_error(path, &source.to_string()))?;
    writer
        .close()
        .map_err(|source| parquet_error(path, &source.to_string()))?;
    pending.commit()
}

/// The columns of [`SITE_COLUMNS`] for `rows`, in order.
fn site_arrays(path: &Path, rows: &[SiteRow]) -> Result<Vec<ArrayRef>> {
    let strings = |value: fn(&SiteRow) -> String| {
        Arc::new(rows.iter().map(value).map(Some).collect::<StringArray>()) as ArrayRef
    };
    let integers = |value: fn(&SiteRow) -> i64| {
        Arc::new(Int64Array::from_iter_values(rows.iter().map(value))) as ArrayRef
    };
    let features = rows
        .iter()
        .map(|row| i64::try_from(row.n_features))
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|_| parquet_error(path, "n_features overflows int64"))?;
    Ok(vec![
        strings(|row| row.site_id.clone()),
        strings(|row| row.protein.clone()),
        strings(|row| row.residue.to_string()),
        integers(|row| i64::from(row.position)),
        strings(|row| row.modification.clone()),
        integers(|row| i64::from(row.multiplicity)),
        strings(|row| row.sample.clone()),
        Arc::new(Float64Array::from_iter_values(
            rows.iter().map(|row| row.log2_ratio),
        )) as ArrayRef,
        Arc::new(Int64Array::from(features)) as ArrayRef,
    ])
}

fn parquet_error(path: &Path, message: &str) -> MokumeError {
    MokumeError::InvalidInput {
        message: format!(
            "failed to write site parquet `{}`: {message}",
            path.display()
        ),
    }
}
