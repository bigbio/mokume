//! Writer for the `features2peptides --save_parquet` peptide intensity matrix.
//!
//! The parquet output contains the same peptide intensity rows as the
//! CSV output. The sample-level Arrow schema is:
//!   * `ProteinName`, `PeptideCanonical`: `string`,
//!   * `SampleID`, `Condition`: `dictionary<int32, string>`,
//!   * `BioReplicate`: `int32`,
//!   * `NormIntensity`: `float` (float32).
//!
//! For `aggregation_level == "run"`, two extra columns are appended before
//! `NormIntensity`:
//!   * `Run`: `string`,
//!   * `TechReplicate`: `int64`.

use std::fmt::Write as _;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, DictionaryArray, Float32Array, Float64Array, Int8Array, Int16Array,
    Int32Array, Int64Array, LargeStringArray, StringArray, StringDictionaryBuilder,
};
use arrow::datatypes::{
    ArrowDictionaryKeyType, DataType, Field, Int8Type, Int16Type, Int32Type, Schema,
};
use arrow::record_batch::RecordBatch;
use mokume_core::{MokumeError, Result};
use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

use crate::PendingOutput;

/// Column header for the protein identifier.
const PROTEIN_NAME: &str = "ProteinName";
/// Preferred peptide-sequence column.
const PEPTIDE_CANONICAL: &str = "PeptideCanonical";
/// Fallback peptide-sequence column.
const PEPTIDE_SEQUENCE: &str = "PeptideSequence";
/// Column header for the sample identifier.
const SAMPLE_ID: &str = "SampleID";
/// Optional condition column.
const CONDITION: &str = "Condition";
/// Column header for the normalized intensity.
const NORM_INTENSITY: &str = "NormIntensity";

const PEPTIDE_WRITE_BATCH_SIZE: usize = 65_536;

/// One row of the peptide intensity matrix to be written to Parquet.
#[derive(Debug, Clone, PartialEq)]
pub struct PeptideParquetRow<'a> {
    pub protein_name: &'a str,
    pub peptide_canonical: &'a str,
    pub sample_id: &'a str,
    pub bio_replicate: i32,
    pub condition: &'a str,
    /// Run identifier and technical replicate, populated only when the matrix
    /// is aggregated at run level (`aggregation_level == "run"`).
    pub run: Option<&'a str>,
    pub tech_replicate: Option<i64>,
    pub norm_intensity: f64,
}

/// A parsed row borrowing text from the current Parquet batch.
pub struct RawPeptideRowRef<'a> {
    pub protein: &'a str,
    pub sample: &'a str,
    pub peptide: Option<&'a str>,
    pub condition: Option<&'a str>,
    pub intensity: Option<f64>,
    pub weight: Option<f64>,
}

/// The optional columns available in a streamed peptide table.
pub struct PeptideParquetLayout {
    pub has_condition: bool,
    pub has_peptide: bool,
}

/// Visit the rows of a peptide-level matrix in file order, retaining only the
/// current Arrow batch. Required columns are `ProteinName`, `SampleID` and
/// `NormIntensity`. The peptide column is `PeptideCanonical` (preferred) or
/// `PeptideSequence`; `Condition` is optional. With `preserve_species`, the
/// peptide keeps modification and charge when both species columns exist. A
/// `weight_column`, when given, must exist and is read into the row weight.
///
/// Mokume's writer dictionary-encodes `SampleID` and `Condition`. The reader
/// accepts `Dictionary(int*, Utf8)` as well as plain `Utf8` and `LargeUtf8`.
/// Intensities may be `Float32`, `Float64`, `Int32`, `Int64` or numeric strings.
/// Null cells become `None`; the caller filters intensities and defaults the
/// condition.
pub fn visit_peptide_parquet(
    path: &Path,
    preserve_species: bool,
    weight_column: Option<&str>,
    mut visit: impl FnMut(RawPeptideRowRef<'_>) -> Result<()>,
) -> Result<PeptideParquetLayout> {
    let file = File::open(path).map_err(|source| MokumeError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|source| parquet_read_error(path, &source.to_string()))?;

    let schema = Arc::clone(builder.schema());
    let columns = PeptideParquetColumns::new(&schema, preserve_species, weight_column)?;

    let reader = builder
        .build()
        .map_err(|source| parquet_read_error(path, &source.to_string()))?;

    let mut species_buffer = String::new();
    for batch in reader {
        let batch = batch.map_err(|source| parquet_read_error(path, &source.to_string()))?;
        columns.visit_batch(&batch, &mut species_buffer, &mut visit)?;
    }
    Ok(PeptideParquetLayout {
        has_condition: columns.condition.is_some(),
        has_peptide: columns.peptide.is_some(),
    })
}

struct PeptideParquetColumns<'a> {
    protein: usize,
    sample: usize,
    intensity: usize,
    condition: Option<usize>,
    weight: Option<(usize, &'a str)>,
    peptide: Option<usize>,
    species: Option<(usize, usize)>,
}

impl<'a> PeptideParquetColumns<'a> {
    fn new(
        schema: &Schema,
        preserve_species: bool,
        weight_column: Option<&'a str>,
    ) -> Result<Self> {
        let protein = require_column(schema, &[PROTEIN_NAME])?;
        let sample = require_column(schema, &[SAMPLE_ID])?;
        let intensity = require_column(schema, &[NORM_INTENSITY])?;
        let condition = find_column(schema, &[CONDITION]);
        let weight = weight_column
            .map(|column| require_column(schema, &[column]).map(|index| (index, column)))
            .transpose()?;
        let peptide = find_column(schema, &[PEPTIDE_CANONICAL, PEPTIDE_SEQUENCE]);
        let species = preserve_species
            .then(|| {
                find_column(schema, &[PEPTIDE_SEQUENCE])
                    .zip(find_column(schema, &["PrecursorCharge"]))
            })
            .flatten();
        Ok(Self {
            protein,
            sample,
            intensity,
            condition,
            weight,
            peptide,
            species,
        })
    }

    fn visit_batch(
        &self,
        batch: &RecordBatch,
        species_buffer: &mut String,
        visit: &mut impl FnMut(RawPeptideRowRef<'_>) -> Result<()>,
    ) -> Result<()> {
        let protein = batch.column(self.protein).as_ref();
        let sample = batch.column(self.sample).as_ref();
        let intensity = batch.column(self.intensity).as_ref();
        let condition = self.condition.map(|index| batch.column(index).as_ref());

        for row in 0..batch.num_rows() {
            visit(RawPeptideRowRef {
                protein: string_value(protein, row, PROTEIN_NAME)?.unwrap_or_default(),
                sample: string_value(sample, row, SAMPLE_ID)?.unwrap_or_default(),
                peptide: parquet_peptide_id(
                    batch,
                    row,
                    self.peptide,
                    self.species,
                    species_buffer,
                )?,
                condition: match condition {
                    Some(array) => string_value(array, row, CONDITION)?,
                    None => None,
                },
                intensity: f64_value(intensity, row, NORM_INTENSITY)?,
                weight: match self.weight {
                    Some((index, column)) => f64_value(batch.column(index).as_ref(), row, column)?,
                    None => None,
                },
            })?;
        }
        Ok(())
    }
}

fn parquet_peptide_id<'a>(
    batch: &'a RecordBatch,
    row: usize,
    peptide_index: Option<usize>,
    species_indices: Option<(usize, usize)>,
    buffer: &'a mut String,
) -> Result<Option<&'a str>> {
    if let Some((sequence, charge)) = species_indices {
        Ok(
            string_value(batch.column(sequence).as_ref(), row, PEPTIDE_SEQUENCE)?
                .zip(f64_value(
                    batch.column(charge).as_ref(),
                    row,
                    "PrecursorCharge",
                )?)
                .filter(|(sequence, charge)| {
                    !sequence.is_empty()
                        && charge.is_finite()
                        && *charge > 0.0
                        && charge.fract() == 0.0
                })
                .map(|(sequence, charge)| {
                    buffer.clear();
                    let _ = write!(buffer, "{sequence}|z{charge}");
                    buffer.as_str()
                }),
        )
    } else {
        peptide_index
            .map(|index| string_value(batch.column(index).as_ref(), row, PEPTIDE_CANONICAL))
            .transpose()
            .map(Option::flatten)
    }
}

/// Resolve the first present column among `candidates`, returning its index.
fn find_column(schema: &Schema, candidates: &[&str]) -> Option<usize> {
    candidates
        .iter()
        .find_map(|name| schema.index_of(name).ok())
}

/// Like [`find_column`], with an error when none of the candidates is present.
fn require_column(schema: &Schema, candidates: &[&str]) -> Result<usize> {
    find_column(schema, candidates).ok_or_else(|| {
        invalid_input(format!(
            "could not find required column `{}` in the peptide parquet",
            candidates.join(" | ")
        ))
    })
}

/// Extract a UTF-8 string cell, decoding `Utf8`, `LargeUtf8`, and dictionary
/// (`Categorical`) encodings. Null cells return `None`.
fn string_value<'a>(array: &'a dyn Array, row: usize, column: &str) -> Result<Option<&'a str>> {
    if array.is_null(row) {
        return Ok(None);
    }
    match array.data_type() {
        DataType::Utf8 => Ok(Some(downcast::<StringArray>(array, column)?.value(row))),
        DataType::LargeUtf8 => Ok(Some(
            downcast::<LargeStringArray>(array, column)?.value(row),
        )),
        DataType::Dictionary(key, value) if value.as_ref() == &DataType::Utf8 => {
            dictionary_string_value(array, row, key.as_ref(), column)
        }
        _ => Err(unsupported_column(column, array)),
    }
}

/// Decode a single value from a `Dictionary(int*, Utf8)` array, dispatching on
/// the integer key type. This accepts categorical columns written by PyArrow,
/// which retains the category codes from pandas as dictionary indices.
fn dictionary_string_value<'a>(
    array: &'a dyn Array,
    row: usize,
    key_type: &DataType,
    column: &str,
) -> Result<Option<&'a str>> {
    match key_type {
        DataType::Int8 => decode_dictionary::<Int8Type>(array, row, column),
        DataType::Int16 => decode_dictionary::<Int16Type>(array, row, column),
        DataType::Int32 => decode_dictionary::<Int32Type>(array, row, column),
        _ => Err(unsupported_column(column, array)),
    }
}

/// Look up `array[row]` in a dictionary array whose keys are `K` and whose values
/// are a `StringArray`. Returns `None` when the key cell is null.
fn decode_dictionary<'a, K>(
    array: &'a dyn Array,
    row: usize,
    column: &str,
) -> Result<Option<&'a str>>
where
    K: ArrowDictionaryKeyType,
    K::Native: TryInto<usize>,
{
    let dictionary = downcast::<DictionaryArray<K>>(array, column)?;
    if dictionary.is_null(row) {
        return Ok(None);
    }
    let values = dictionary
        .values()
        .as_any()
        .downcast_ref::<StringArray>()
        .ok_or_else(|| {
            invalid_input(format!("dictionary column `{column}` values are not utf8"))
        })?;
    let key = dictionary.keys().value(row);
    let index: usize = key
        .try_into()
        .map_err(|_| invalid_input(format!("dictionary column `{column}` key is out of range")))?;
    Ok(Some(values.value(index)))
}

/// Extract a numeric cell as `f64`, accepting the float/int encodings a peptide
/// matrix may use, plus a numeric string.
/// Null cells return `None`.
fn f64_value(array: &dyn Array, row: usize, column: &str) -> Result<Option<f64>> {
    if array.is_null(row) {
        return Ok(None);
    }
    match array.data_type() {
        DataType::Float32 => Ok(Some(f64::from(
            downcast::<Float32Array>(array, column)?.value(row),
        ))),
        DataType::Float64 => Ok(Some(downcast::<Float64Array>(array, column)?.value(row))),
        DataType::Utf8 => {
            parse_numeric_string(downcast::<StringArray>(array, column)?.value(row), column)
        }
        DataType::LargeUtf8 => parse_numeric_string(
            downcast::<LargeStringArray>(array, column)?.value(row),
            column,
        ),
        _ => integer_f64_value(array, row, column),
    }
}

fn integer_f64_value(array: &dyn Array, row: usize, column: &str) -> Result<Option<f64>> {
    match array.data_type() {
        DataType::Int8 => Ok(Some(f64::from(
            downcast::<Int8Array>(array, column)?.value(row),
        ))),
        DataType::Int16 => Ok(Some(f64::from(
            downcast::<Int16Array>(array, column)?.value(row),
        ))),
        DataType::Int32 => Ok(Some(f64::from(
            downcast::<Int32Array>(array, column)?.value(row),
        ))),
        DataType::Int64 => Ok(Some(
            downcast::<Int64Array>(array, column)?.value(row) as f64
        )),
        _ => Err(unsupported_column(column, array)),
    }
}

/// Parse a numeric cell stored as text; an empty cell is treated as missing.
fn parse_numeric_string(raw: &str, column: &str) -> Result<Option<f64>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    trimmed
        .parse::<f64>()
        .map(Some)
        .map_err(|_| invalid_input(format!("`{trimmed}` in column `{column}` is not numeric")))
}

fn downcast<'a, T: 'static>(array: &'a dyn Array, column: &str) -> Result<&'a T> {
    array
        .as_any()
        .downcast_ref::<T>()
        .ok_or_else(|| unsupported_column(column, array))
}

fn unsupported_column(column: &str, array: &dyn Array) -> MokumeError {
    invalid_input(format!(
        "unsupported peptide-parquet column `{column}` type: {}",
        array.data_type()
    ))
}

fn parquet_read_error(path: &Path, message: &str) -> MokumeError {
    invalid_input(format!("failed to read `{}`: {message}", path.display()))
}

/// Write ordered peptide rows in batches, keeping the previous file until close succeeds.
pub struct PeptideParquetWriter<'a> {
    writer: ArrowWriter<File>,
    pending: PendingOutput,
    path: PathBuf,
    schema: Arc<Schema>,
    run_mode: bool,
    rows: Vec<PeptideParquetRow<'a>>,
}

impl<'a> PeptideParquetWriter<'a> {
    pub fn new(path: &Path, run_mode: bool) -> Result<Self> {
        let schema = Arc::new(peptide_schema(run_mode));
        let pending = PendingOutput::new(path)?;
        let file = File::create(pending.path()).map_err(|source| MokumeError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let writer = ArrowWriter::try_new(file, Arc::clone(&schema), None)
            .map_err(|source| parquet_error(path, &source.to_string()))?;
        Ok(Self {
            writer,
            pending,
            path: path.to_path_buf(),
            schema,
            run_mode,
            rows: Vec::new(),
        })
    }

    pub fn push(&mut self, row: PeptideParquetRow<'a>) -> Result<()> {
        self.rows.push(row);
        if self.rows.len() == PEPTIDE_WRITE_BATCH_SIZE {
            self.flush_batch()?;
        }
        Ok(())
    }

    fn flush_batch(&mut self) -> Result<()> {
        if !self.rows.is_empty() {
            let batch = peptide_batch(&self.schema, &self.rows, self.run_mode)?;
            self.writer
                .write(&batch)
                .map_err(|source| parquet_error(&self.path, &source.to_string()))?;
            self.rows.clear();
        }
        Ok(())
    }

    pub fn finish(mut self) -> Result<()> {
        self.flush_batch()?;
        self.writer
            .close()
            .map_err(|source| parquet_error(&self.path, &source.to_string()))?;
        self.pending.commit()
    }
}

fn dictionary_field(name: &str) -> Field {
    Field::new(
        name,
        DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
        false,
    )
}

fn peptide_schema(run_mode: bool) -> Schema {
    let mut fields = vec![
        Field::new(PROTEIN_NAME, DataType::Utf8, false),
        Field::new(PEPTIDE_CANONICAL, DataType::Utf8, false),
        dictionary_field(SAMPLE_ID),
        Field::new("BioReplicate", DataType::Int32, false),
        dictionary_field(CONDITION),
    ];
    if run_mode {
        fields.push(Field::new("Run", DataType::Utf8, false));
        fields.push(Field::new("TechReplicate", DataType::Int64, false));
    }
    fields.push(Field::new(NORM_INTENSITY, DataType::Float32, false));
    Schema::new(fields)
}

fn dictionary_array<'a>(values: impl Iterator<Item = &'a str>) -> Result<ArrayRef> {
    let mut builder = StringDictionaryBuilder::<Int32Type>::new();
    for value in values {
        builder
            .append(value)
            .map_err(|source| invalid_input(format!("dictionary encode failed: {source}")))?;
    }
    Ok(Arc::new(builder.finish()) as ArrayRef)
}

fn peptide_batch(
    schema: &Arc<Schema>,
    rows: &[PeptideParquetRow<'_>],
    run_mode: bool,
) -> Result<RecordBatch> {
    let protein = Arc::new(StringArray::from(
        rows.iter().map(|row| row.protein_name).collect::<Vec<_>>(),
    )) as ArrayRef;
    let peptide = Arc::new(StringArray::from(
        rows.iter()
            .map(|row| row.peptide_canonical)
            .collect::<Vec<_>>(),
    )) as ArrayRef;
    let sample = dictionary_array(rows.iter().map(|row| row.sample_id))?;
    let bio = Arc::new(Int32Array::from(
        rows.iter().map(|row| row.bio_replicate).collect::<Vec<_>>(),
    )) as ArrayRef;
    let condition = dictionary_array(rows.iter().map(|row| row.condition))?;
    let intensity = Arc::new(Float32Array::from(
        rows.iter()
            .map(|row| row.norm_intensity as f32)
            .collect::<Vec<_>>(),
    )) as ArrayRef;

    let mut columns = vec![protein, peptide, sample, bio, condition];
    if run_mode {
        let run = Arc::new(StringArray::from(
            rows.iter()
                .map(|row| row.run.unwrap_or_default())
                .collect::<Vec<_>>(),
        )) as ArrayRef;
        let tech = Arc::new(Int64Array::from(
            rows.iter()
                .map(|row| row.tech_replicate.unwrap_or(1))
                .collect::<Vec<_>>(),
        )) as ArrayRef;
        columns.push(run);
        columns.push(tech);
    }
    columns.push(intensity);

    RecordBatch::try_new(Arc::clone(schema), columns)
        .map_err(|source| invalid_input(format!("failed to build peptide batch: {source}")))
}

fn parquet_error(path: &Path, message: &str) -> MokumeError {
    invalid_input(format!("failed to write `{}`: {message}", path.display()))
}

fn invalid_input(message: impl Into<String>) -> MokumeError {
    MokumeError::InvalidInput {
        message: message.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{Array, DictionaryArray};
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

    type TestError = Box<dyn std::error::Error>;
    type TestResult = std::result::Result<(), TestError>;

    #[derive(Debug, PartialEq)]
    struct RawPeptideRow {
        protein: String,
        sample: String,
        peptide: Option<String>,
        condition: Option<String>,
        intensity: Option<f64>,
        weight: Option<f64>,
    }

    #[derive(Debug, PartialEq)]
    struct RawPeptideTable {
        rows: Vec<RawPeptideRow>,
        has_condition: bool,
        has_peptide: bool,
    }

    fn read_peptide_parquet_with_weights(
        path: &Path,
        preserve_species: bool,
        weight_column: Option<&str>,
    ) -> Result<RawPeptideTable> {
        let mut rows = Vec::new();
        let layout = visit_peptide_parquet(path, preserve_species, weight_column, |row| {
            rows.push(RawPeptideRow {
                protein: row.protein.to_owned(),
                sample: row.sample.to_owned(),
                peptide: row.peptide.map(ToOwned::to_owned),
                condition: row.condition.map(ToOwned::to_owned),
                intensity: row.intensity,
                weight: row.weight,
            });
            Ok(())
        })?;
        Ok(RawPeptideTable {
            rows,
            has_condition: layout.has_condition,
            has_peptide: layout.has_peptide,
        })
    }

    fn read_peptide_parquet(path: &Path) -> Result<RawPeptideTable> {
        read_peptide_parquet_with_weights(path, false, None)
    }

    fn read_peptide_parquet_with_species(path: &Path) -> Result<RawPeptideTable> {
        read_peptide_parquet_with_weights(path, true, None)
    }

    fn read_back(path: &Path) -> std::result::Result<RecordBatch, TestError> {
        let file = File::open(path)?;
        let mut reader = ParquetRecordBatchReaderBuilder::try_new(file)?.build()?;
        reader.next().expect("empty parquet").map_err(Into::into)
    }

    fn schema_names(batch: &RecordBatch) -> Vec<String> {
        batch
            .schema()
            .fields()
            .iter()
            .map(|field| field.name().clone())
            .collect()
    }

    fn dictionary_strings(array: &dyn Array) -> std::result::Result<Vec<String>, TestError> {
        let dict = array
            .as_any()
            .downcast_ref::<DictionaryArray<Int32Type>>()
            .expect("expected dictionary array");
        let values = dict
            .values()
            .as_any()
            .downcast_ref::<StringArray>()
            .expect("dictionary values are not utf8");
        let mut out = Vec::with_capacity(dict.len());
        for index in 0..dict.len() {
            let key = dict.keys().value(index);
            out.push(values.value(key as usize).to_owned());
        }
        Ok(out)
    }

    #[test]
    fn sample_mode_schema_and_values_match_python() -> TestResult {
        let dir = tempfile::Builder::new()
            .prefix(&format!("mokume_pq_sample_{}_", std::process::id()))
            .tempdir()?;
        let path = dir.path().join("pep.parquet");
        let mut writer = PeptideParquetWriter::new(&path, false)?;
        writer.push(PeptideParquetRow {
            protein_name: "P1",
            peptide_canonical: "APEPTIDECK",
            sample_id: "run1",
            bio_replicate: 1,
            condition: "run1",
            run: None,
            tech_replicate: None,
            norm_intensity: 200.0,
        })?;
        writer.finish()?;

        let batch = read_back(&path)?;
        assert_eq!(
            schema_names(&batch),
            vec![
                "ProteinName",
                "PeptideCanonical",
                "SampleID",
                "BioReplicate",
                "Condition",
                "NormIntensity",
            ]
        );
        assert_eq!(batch.column(3).data_type(), &DataType::Int32);
        assert_eq!(batch.column(5).data_type(), &DataType::Float32);
        assert_eq!(
            dictionary_strings(batch.column(2))?,
            vec!["run1".to_owned()]
        );
        let intensity = batch
            .column(5)
            .as_any()
            .downcast_ref::<Float32Array>()
            .expect("NormIntensity is not float32");
        assert_eq!(intensity.value(0), 200.0_f32);
        Ok(())
    }

    #[test]
    fn sample_and_condition_dictionaries_hold_more_than_128_values() -> TestResult {
        let dir = tempfile::Builder::new()
            .prefix(&format!("mokume_pq_wide_{}_", std::process::id()))
            .tempdir()?;
        for count in [128_usize, 129, 300] {
            let path = dir.path().join(format!("pep_{count}.parquet"));
            let expected_samples = (0..count)
                .map(|index| format!("sample{index}"))
                .collect::<Vec<_>>();
            let expected_conditions = (0..count)
                .map(|index| format!("condition{index}"))
                .collect::<Vec<_>>();
            let mut writer = PeptideParquetWriter::new(&path, false)?;
            for (sample, condition) in expected_samples.iter().zip(&expected_conditions) {
                writer.push(PeptideParquetRow {
                    protein_name: "P1",
                    peptide_canonical: "PEPTIDEK",
                    sample_id: sample,
                    bio_replicate: 1,
                    condition,
                    run: None,
                    tech_replicate: None,
                    norm_intensity: 1.0,
                })?;
            }
            writer.finish()?;

            let batch = read_back(&path)?;
            assert_eq!(dictionary_strings(batch.column(2))?, expected_samples);
            assert_eq!(dictionary_strings(batch.column(4))?, expected_conditions);
            assert_eq!(read_peptide_parquet(&path)?.rows.len(), count);
        }
        Ok(())
    }

    #[test]
    fn streaming_writer_preserves_order_across_a_batch_boundary() -> TestResult {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("peptides.parquet");
        let mut writer = PeptideParquetWriter::new(&path, false)?;
        for index in 0..=PEPTIDE_WRITE_BATCH_SIZE {
            let sample = if index % 2 == 0 { "S1" } else { "S2" };
            writer.push(PeptideParquetRow {
                protein_name: "P1",
                peptide_canonical: "PEPTIDEK",
                sample_id: sample,
                bio_replicate: 1,
                condition: "A",
                run: None,
                tech_replicate: None,
                norm_intensity: index as f64,
            })?;
        }
        writer.finish()?;

        let table = read_peptide_parquet(&path)?;
        assert_eq!(table.rows.len(), PEPTIDE_WRITE_BATCH_SIZE + 1);
        for (index, row) in table.rows.iter().enumerate() {
            assert_eq!(row.intensity, Some(index as f64));
            assert_eq!(row.sample, if index % 2 == 0 { "S1" } else { "S2" });
        }
        Ok(())
    }

    #[test]
    fn streaming_writer_keeps_the_schema_when_empty() -> TestResult {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("empty.parquet");
        PeptideParquetWriter::new(&path, true)?.finish()?;

        let builder = ParquetRecordBatchReaderBuilder::try_new(File::open(&path)?)?;
        assert_eq!(builder.schema().as_ref(), &peptide_schema(true));
        assert_eq!(builder.metadata().file_metadata().num_rows(), 0);
        Ok(())
    }

    #[test]
    fn run_mode_appends_run_and_tech_replicate_before_intensity() -> TestResult {
        let dir = tempfile::Builder::new()
            .prefix(&format!("mokume_pq_run_{}_", std::process::id()))
            .tempdir()?;
        let path = dir.path().join("pep_run.parquet");
        let mut writer = PeptideParquetWriter::new(&path, true)?;
        writer.push(PeptideParquetRow {
            protein_name: "P1",
            peptide_canonical: "PEPTIDEAK",
            sample_id: "run2",
            bio_replicate: 1,
            condition: "run2",
            run: Some("run2"),
            tech_replicate: Some(1),
            norm_intensity: 300.0,
        })?;
        writer.finish()?;

        let batch = read_back(&path)?;
        assert_eq!(
            schema_names(&batch),
            vec![
                "ProteinName",
                "PeptideCanonical",
                "SampleID",
                "BioReplicate",
                "Condition",
                "Run",
                "TechReplicate",
                "NormIntensity",
            ]
        );
        assert_eq!(batch.column(5).data_type(), &DataType::Utf8);
        assert_eq!(batch.column(6).data_type(), &DataType::Int64);
        assert_eq!(batch.column(7).data_type(), &DataType::Float32);
        Ok(())
    }

    fn write_sample_round_trip_fixture(path: &Path) -> TestResult {
        let mut writer = PeptideParquetWriter::new(path, false)?;
        for row in [
            PeptideParquetRow {
                protein_name: "P1",
                peptide_canonical: "APEPTIDECK",
                sample_id: "S1",
                bio_replicate: 1,
                condition: "A",
                run: None,
                tech_replicate: None,
                norm_intensity: 200.0,
            },
            PeptideParquetRow {
                protein_name: "P2",
                peptide_canonical: "ALYAAEK",
                sample_id: "S2",
                bio_replicate: 2,
                condition: "B",
                run: None,
                tech_replicate: None,
                norm_intensity: 50.0,
            },
        ] {
            writer.push(row)?;
        }
        writer.finish()?;
        Ok(())
    }

    #[test]
    fn read_peptide_parquet_round_trips_sample_mode() -> TestResult {
        let dir = tempfile::Builder::new()
            .prefix(&format!("mokume_pq_read_{}_", std::process::id()))
            .tempdir()?;
        let path = dir.path().join("read_sample.parquet");
        write_sample_round_trip_fixture(&path)?;

        let table = read_peptide_parquet(&path)?;
        assert_eq!(read_peptide_parquet_with_species(&path)?, table);
        assert!(table.has_condition);
        assert!(table.has_peptide);
        assert_eq!(
            table.rows,
            vec![
                RawPeptideRow {
                    protein: "P1".to_owned(),
                    sample: "S1".to_owned(),
                    peptide: Some("APEPTIDECK".to_owned()),
                    condition: Some("A".to_owned()),
                    intensity: Some(200.0),
                    weight: None,
                },
                RawPeptideRow {
                    protein: "P2".to_owned(),
                    sample: "S2".to_owned(),
                    peptide: Some("ALYAAEK".to_owned()),
                    condition: Some("B".to_owned()),
                    intensity: Some(50.0),
                    weight: None,
                },
            ]
        );
        Ok(())
    }

    #[test]
    fn read_peptide_parquet_ignores_run_level_extra_columns() -> TestResult {
        let dir = tempfile::Builder::new()
            .prefix(&format!("mokume_pq_read_run_{}_", std::process::id()))
            .tempdir()?;
        let path = dir.path().join("read_run.parquet");
        let mut writer = PeptideParquetWriter::new(&path, true)?;
        writer.push(PeptideParquetRow {
            protein_name: "P1",
            peptide_canonical: "PEPTIDEAK",
            sample_id: "S1",
            bio_replicate: 1,
            condition: "A",
            run: Some("run2"),
            tech_replicate: Some(1),
            norm_intensity: 300.0,
        })?;
        writer.finish()?;

        let table = read_peptide_parquet(&path)?;
        assert!(table.has_condition);
        assert!(table.has_peptide);
        assert_eq!(
            table.rows,
            vec![RawPeptideRow {
                protein: "P1".to_owned(),
                sample: "S1".to_owned(),
                peptide: Some("PEPTIDEAK".to_owned()),
                condition: Some("A".to_owned()),
                intensity: Some(300.0),
                weight: None,
            }]
        );
        Ok(())
    }

    #[test]
    fn read_peptide_species_retains_modifications_and_int16_charge() -> TestResult {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("species.parquet");
        let schema = Arc::new(Schema::new(vec![
            Field::new("ProteinName", DataType::Utf8, false),
            Field::new("SampleID", DataType::Utf8, false),
            Field::new("NormIntensity", DataType::Float64, false),
            Field::new("PeptideCanonical", DataType::Utf8, false),
            Field::new("PeptideSequence", DataType::Utf8, false),
            Field::new("PrecursorCharge", DataType::Int16, true),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(StringArray::from(vec!["P", "P", "P", "P"])) as ArrayRef,
                Arc::new(StringArray::from(vec!["S1", "S1", "S2", "S2"])),
                Arc::new(Float64Array::from(vec![1.0, 2.0, 3.0, 4.0])),
                Arc::new(StringArray::from(vec![
                    "PEPTIDEK", "PEPTIDEK", "PEPTIDEK", "PEPTIDEK",
                ])),
                Arc::new(StringArray::from(vec![
                    "PEPTIDEK",
                    "PEP[UNIMOD:35]TIDEK",
                    "PEPTIDEK",
                    "",
                ])),
                Arc::new(Int16Array::from(vec![Some(2), Some(3), None, Some(2)])),
            ],
        )?;
        let mut writer = ArrowWriter::try_new(File::create(&path)?, schema, None)?;
        writer.write(&batch)?;
        writer.close()?;
        let species = read_peptide_parquet_with_species(&path)?;
        assert_eq!(species.rows[0].peptide.as_deref(), Some("PEPTIDEK|z2"));
        assert_eq!(
            species.rows[1].peptide.as_deref(),
            Some("PEP[UNIMOD:35]TIDEK|z3")
        );
        assert_eq!(species.rows[2].peptide, None);
        // An empty sequence has no species, as in CSV input.
        assert_eq!(species.rows[3].peptide, None);
        assert_eq!(
            read_peptide_parquet(&path)?.rows[1].peptide.as_deref(),
            Some("PEPTIDEK")
        );
        Ok(())
    }

    #[test]
    fn read_peptide_parquet_with_weights_reads_the_named_column() -> TestResult {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("weights.parquet");
        let schema = Arc::new(Schema::new(vec![
            Field::new("ProteinName", DataType::Utf8, false),
            Field::new("SampleID", DataType::Utf8, false),
            Field::new("NormIntensity", DataType::Float64, false),
            Field::new("Weight", DataType::Float64, true),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(StringArray::from(vec!["P", "P"])) as ArrayRef,
                Arc::new(StringArray::from(vec!["S1", "S2"])),
                Arc::new(Float64Array::from(vec![1.0, 2.0])),
                Arc::new(Float64Array::from(vec![Some(0.5), None])),
            ],
        )?;
        let mut writer = ArrowWriter::try_new(File::create(&path)?, schema, None)?;
        writer.write(&batch)?;
        writer.close()?;
        let table = read_peptide_parquet_with_weights(&path, false, Some("Weight"))?;
        let weights = table.rows.iter().map(|row| row.weight).collect::<Vec<_>>();
        assert_eq!(weights, [Some(0.5), None]);
        assert!(
            read_peptide_parquet(&path)?
                .rows
                .iter()
                .all(|row| row.weight.is_none())
        );
        let Err(error) = read_peptide_parquet_with_weights(&path, false, Some("Quality")) else {
            panic!("a missing weight column was accepted");
        };
        assert!(error.to_string().contains("`Quality`"), "{error}");
        Ok(())
    }

    #[test]
    fn read_peptide_parquet_errors_on_missing_required_column() -> TestResult {
        use arrow::array::Float32Array;

        let dir = tempfile::Builder::new()
            .prefix(&format!("mokume_pq_read_bad_{}_", std::process::id()))
            .tempdir()?;
        let path = dir.path().join("read_bad.parquet");

        // A parquet without `SampleID` must be rejected, not silently mis-read.
        let schema = Arc::new(Schema::new(vec![
            Field::new("ProteinName", DataType::Utf8, false),
            Field::new("NormIntensity", DataType::Float32, false),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(StringArray::from(vec!["P1"])) as ArrayRef,
                Arc::new(Float32Array::from(vec![10.0_f32])) as ArrayRef,
            ],
        )?;
        let file = File::create(&path)?;
        let mut writer = ArrowWriter::try_new(file, schema, None)?;
        writer.write(&batch)?;
        writer.close()?;

        assert!(read_peptide_parquet(&path).is_err());
        Ok(())
    }
}
