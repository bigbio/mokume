//! The `modification_candidates` of a QPX PSM row.

use arrow::array::{Array, StructArray};
use mokume_core::Result;

use crate::psm::optional_bool;
use crate::qpx::{list_row_values, optional_f64_value, optional_i32_value, optional_string_value};

use super::{LOCAL_FLR_SCORE, SITE_SCORE, invalid_input};

/// One candidate placement of a modification on a peptide.
pub(super) struct Candidate {
    /// 1-based peptide residue; 0 is the N-terminus, past the last residue the C-terminus.
    pub(super) position: i32,
    pub(super) accession: Option<String>,
    pub(super) assigned: bool,
    /// The producer's localization probability, e.g. onsite PhosphoRS or andes IPF.
    pub(super) probability: Option<f64>,
    pub(super) local_flr: Option<f64>,
    pub(super) site_score: Option<f64>,
}

pub(super) fn read_candidates(array: &dyn Array, row: usize) -> Result<Vec<Candidate>> {
    let Some(values) = list_row_values(array, row, "modification_candidates")? else {
        return Ok(Vec::new());
    };
    let fields = values
        .as_any()
        .downcast_ref::<StructArray>()
        .ok_or_else(|| invalid_input("modification_candidates must be a list of structs"))?;
    let position = struct_field(fields, "position")?;
    let accession = struct_field(fields, "accession")?;
    let assigned = struct_field(fields, "assigned")?;
    let probability = fields
        .column_by_name("probability")
        .map(|column| column.as_ref());
    let scores = fields
        .column_by_name("scores")
        .map(|column| column.as_ref());
    let mut candidates = Vec::with_capacity(fields.len());
    for index in 0..fields.len() {
        if fields.is_null(index) {
            continue;
        }
        let Some(position) = optional_i32_value(position, index, "position")? else {
            continue;
        };
        let (local_flr, site_score) = lucxor_scores(scores, index)?;
        candidates.push(Candidate {
            position,
            accession: optional_string_value(accession, index, "accession")?,
            assigned: optional_bool(assigned, index, "assigned")?.unwrap_or(false),
            probability: probability_of(probability, index)?,
            local_flr,
            site_score,
        });
    }
    Ok(candidates)
}

/// The `probability` of one candidate, when the producer wrote one.
fn probability_of(column: Option<&dyn Array>, index: usize) -> Result<Option<f64>> {
    match column {
        Some(column) => optional_f64_value(column, index, "probability"),
        None => Ok(None),
    }
}

/// The local FLR and site score of one candidate, when LucXor scored it.
fn lucxor_scores(scores: Option<&dyn Array>, index: usize) -> Result<(Option<f64>, Option<f64>)> {
    let Some(values) = scores
        .map(|scores| list_row_values(scores, index, "scores"))
        .transpose()?
        .flatten()
    else {
        return Ok((None, None));
    };
    let fields = values
        .as_any()
        .downcast_ref::<StructArray>()
        .ok_or_else(|| invalid_input("modification_candidates.scores must be a list of structs"))?;
    let names = struct_field(fields, "score_name")?;
    let score_values = struct_field(fields, "score_value")?;
    let (mut local_flr, mut site_score) = (None, None);
    for score in 0..fields.len() {
        match optional_string_value(names, score, "score_name")?.as_deref() {
            Some(LOCAL_FLR_SCORE) => {
                local_flr = optional_f64_value(score_values, score, "score_value")?;
            }
            Some(SITE_SCORE) => {
                site_score = optional_f64_value(score_values, score, "score_value")?;
            }
            _ => {}
        }
    }
    Ok((local_flr, site_score))
}

fn struct_field<'a>(fields: &'a StructArray, name: &str) -> Result<&'a dyn Array> {
    fields
        .column_by_name(name)
        .map(|column| column.as_ref())
        .ok_or_else(|| invalid_input(format!("missing modification_candidates field `{name}`")))
}
