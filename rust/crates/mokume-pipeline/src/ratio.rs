mod plexes;

use std::sync::Arc;

use crate::aggregation::{
    AggregationMeasurement, RatioAggregation, RatioFractionMerge, RatioNormalization, RatioPsm,
    RatioPsmKey,
};
use crate::plex::{RunPlexes, derive_run_plexes};
use crate::state::CellKey;
use crate::{
    BTreeSet, DEFAULT_REFERENCE_REGEX, FeatureToProteinsConfig, HashMap, HashSet, IrsConfig,
    IrsMissingReference, MokumeError, PeptideId, ProteinId, RatioConfig, RegexBuilder, Result,
    SampleId, SdrfRawTable, SdrfTable, invalid_input, median_finite,
};
use plexes::{MeasuredPlexes, validate_plex_references};

impl RatioAggregation {
    pub(crate) fn from_config(
        config: &FeatureToProteinsConfig,
        sdrf: Option<&SdrfTable>,
        raw_sdrf: Option<&SdrfRawTable>,
    ) -> Result<Self> {
        let Some(sdrf) = sdrf else {
            return Err(invalid_input("Ratio quantification requires --sdrf option"));
        };
        let raw_sdrf = raw_sdrf.ok_or_else(|| {
            invalid_input("Ratio quantification requires readable raw SDRF metadata")
        })?;
        Self::from_options(
            &config.irs,
            &config.ratio,
            config.filtering.min_unique_peptides,
            sdrf,
            raw_sdrf,
        )
    }

    /// A ratio aggregation with the reference samples, plexes and options of
    /// `irs` and `ratio`; each of its "proteins" needs `min_unique_peptides`
    /// peptides with a ratio.
    pub(crate) fn from_options(
        irs: &IrsConfig,
        ratio: &RatioConfig,
        min_unique_peptides: usize,
        sdrf: &SdrfTable,
        raw_sdrf: &SdrfRawTable,
    ) -> Result<Self> {
        let plexes = Arc::new(derive_run_plexes(
            sdrf,
            raw_sdrf,
            irs.plex_column.as_deref(),
        )?);
        let (reference_samples, reference_source) =
            resolve_ratio_reference_samples(sdrf, raw_sdrf, irs, &plexes)?;
        Ok(Self {
            records: Vec::new(),
            replicate_maxima: Default::default(),
            sample_names: HashMap::new(),
            reference_samples,
            reference_source,
            drop_plexes_without_reference: irs.missing_reference == IrsMissingReference::Drop,
            plexes,
            channel_plexes: HashMap::new(),
            measured: HashSet::new(),
            without_plex: BTreeSet::new(),
            fraction_merge: parse_ratio_fraction_merge(&ratio.fraction_merge)?,
            normalization: parse_ratio_normalization(&ratio.normalization)?,
            min_unique_peptides,
            peptide_ratios: HashMap::new(),
        })
    }

    pub(crate) fn push(&mut self, measurement: AggregationMeasurement<'_>) {
        self.sample_names
            .entry(measurement.sample)
            .or_insert_with(|| measurement.sample_name.to_owned());
        let label = measurement.label.unwrap_or_default();
        let Some(plex) = self.plex_of(measurement.data_file, label) else {
            self.without_plex.insert((
                measurement.sample_name.to_owned(),
                measurement.data_file.to_owned(),
                label.to_owned(),
            ));
            return;
        };
        self.measured.insert((measurement.sample, plex));
        let record = RatioPsm {
            protein: measurement.protein,
            peptide: measurement.canonical,
            precursor: measurement.peptide,
            sample: measurement.sample,
            plex,
            intensity: measurement.intensity,
        };
        if self.fraction_merge == RatioFractionMerge::Max
            && let Some(replicate) = measurement.replicate
        {
            if usable_ratio_intensity(record.intensity) {
                self.replicate_maxima
                    .push(record.key(), replicate, [record.intensity]);
            }
        } else {
            self.records.push(record);
        }
    }

    fn plex_of(&mut self, data_file: &str, label: &str) -> Option<u32> {
        if let Some(plex) = self
            .channel_plexes
            .get(data_file)
            .and_then(|labels| labels.get(label))
        {
            return *plex;
        }
        let plex = self.plexes.plex(
            &mokume_io::normalize_file_key(data_file),
            &mokume_io::normalize_label_key(label),
        );
        self.channel_plexes
            .entry(data_file.to_owned())
            .or_default()
            .insert(label.to_owned(), plex);
        plex
    }

    fn measured_references(&self) -> HashSet<(SampleId, u32)> {
        self.measured
            .iter()
            .copied()
            .filter(|(sample, plex)| {
                self.reference_samples
                    .contains(&(self.sample_names[sample].clone(), *plex))
            })
            .collect()
    }

    /// The median peptide ratio of each (protein, sample) with at least
    /// `min_unique_peptides` peptides that have a ratio.
    ///
    /// Fails when the measured samples cannot all get a ratio; see
    /// [`validate_plex_references`].
    pub(crate) fn finalize(mut self) -> Result<HashMap<CellKey, f64>> {
        let references = self.measured_references();
        validate_plex_references(
            MeasuredPlexes::new(
                &self.plexes,
                &self.sample_names,
                &references,
                &self.measured,
                &self.without_plex,
            ),
            &self.reference_source,
            self.drop_plexes_without_reference,
        )?;
        self.settle(&references);
        Ok(ratio_protein_medians(
            self.peptide_ratios,
            self.min_unique_peptides,
        ))
    }

    /// Peptides with a ratio per (protein, sample): the peptides the protein
    /// ratio is the median of.
    pub(crate) fn peptide_counts(&mut self) -> HashMap<CellKey, usize> {
        self.settle(&self.measured_references());
        let mut counts = HashMap::new();
        for &(protein, _, sample) in self.peptide_ratios.keys() {
            *counts.entry(CellKey { protein, sample }).or_insert(0) += 1;
        }
        counts
    }

    /// Reduce the buffered PSMs to one log2 ratio per (protein, peptide,
    /// sample). Within each plex a precursor (peptidoform and charge) has a
    /// ratio when it has a positive intensity in the sample and in the plex
    /// reference, and a peptide's ratio is the median over its precursors. A
    /// sample measured in several plexes, such as the two runs of a label swap,
    /// takes the median of its plex ratios, so each plex counts once.
    fn settle(&mut self, references: &HashSet<(SampleId, u32)>) {
        let records = std::mem::take(&mut self.records);
        let mut averaged = average_ratio_fractions(&records, self.fraction_merge);
        averaged.extend(self.replicate_maxima.take_means().map(
            |((protein, peptide, precursor, sample, plex), [intensity])| {
                (protein, peptide, precursor, sample, plex, intensity)
            },
        ));
        let reference_intensity = ratio_reference_intensities(&averaged, references);
        let mut plex_ratios =
            ratio_peptide_log2_ratios(&averaged, references, &reference_intensity)
                .into_iter()
                .filter_map(|(key, mut ratios)| {
                    median_finite(&mut ratios).map(|ratio| (key, ratio))
                })
                .collect::<HashMap<_, _>>();
        if self.normalization == RatioNormalization::Median {
            centre_plex_medians(&mut plex_ratios);
        }
        let mut by_peptide = HashMap::<(ProteinId, PeptideId, SampleId), Vec<f64>>::new();
        for ((protein, peptide, sample, _), ratio) in plex_ratios {
            by_peptide
                .entry((protein, peptide, sample))
                .or_default()
                .push(ratio);
        }
        self.peptide_ratios.extend(
            by_peptide.into_iter().filter_map(|(key, mut ratios)| {
                median_finite(&mut ratios).map(|ratio| (key, ratio))
            }),
        );
    }
}

impl RatioPsm {
    fn key(&self) -> RatioPsmKey {
        (
            self.protein,
            self.peptide,
            self.precursor,
            self.sample,
            self.plex,
        )
    }
}

/// A (protein, peptide, sample, plex) key.
type PlexPeptideKey = (ProteinId, PeptideId, SampleId, u32);

/// Subtract from each peptide ratio the median peptide ratio of its sample in
/// its plex, since a mixing error belongs to one plex.
fn centre_plex_medians(plex_ratios: &mut HashMap<PlexPeptideKey, f64>) {
    let mut by_sample = HashMap::<(SampleId, u32), Vec<f64>>::new();
    for (&(_, _, sample, plex), &ratio) in plex_ratios.iter() {
        by_sample.entry((sample, plex)).or_default().push(ratio);
    }
    let medians = by_sample
        .into_iter()
        .filter_map(|(key, mut ratios)| median_finite(&mut ratios).map(|m| (key, m)))
        .collect::<HashMap<_, _>>();
    for (&(_, _, sample, plex), ratio) in plex_ratios.iter_mut() {
        if let Some(median) = medians.get(&(sample, plex)) {
            *ratio -= median;
        }
    }
}

/// Every reference sample must be a `source name` in the SDRF, so a misspelled
/// name fails before the data is read, with a message that names it.
fn validate_reference_samples(sdrf: &SdrfTable, reference_samples: &[String]) -> Result<()> {
    let sdrf_samples = sdrf
        .records()
        .iter()
        .map(|record| record.sample_accession.as_str())
        .collect::<HashSet<_>>();
    let unknown = reference_samples
        .iter()
        .filter(|sample| !sdrf_samples.contains(sample.as_str()))
        .map(|sample| format!("`{sample}`"))
        .collect::<Vec<_>>();
    if unknown.is_empty() {
        return Ok(());
    }
    Err(invalid_input(format!(
        "Ratio reference sample {} is not a `source name` in the SDRF",
        unknown.join(", ")
    )))
}

fn parse_ratio_normalization(value: &str) -> Result<RatioNormalization> {
    match value.trim().to_ascii_lowercase().as_str() {
        "none" => Ok(RatioNormalization::None),
        "median" => Ok(RatioNormalization::Median),
        other => Err(invalid_input(format!(
            "unknown ratio normalization `{other}`; use none or median"
        ))),
    }
}

fn parse_ratio_fraction_merge(value: &str) -> Result<RatioFractionMerge> {
    match value.trim().to_ascii_lowercase().as_str() {
        "mean" => Ok(RatioFractionMerge::Mean),
        "max" => Ok(RatioFractionMerge::Max),
        _ => Err(MokumeError::NotImplemented {
            stage: "ratio-fraction-merge",
        }),
    }
}

pub(crate) fn detect_reference_samples(
    raw: &SdrfRawTable,
    reference_regex: &str,
) -> Result<Vec<String>> {
    let sample_col = raw
        .column_index("source name")
        .ok_or_else(|| invalid_input("SDRF reference detection requires a `source name` column"))?;
    let scan_cols = raw
        .headers()
        .iter()
        .enumerate()
        .filter_map(|(index, header)| {
            (header.starts_with("factor value[") || header.starts_with("characteristics["))
                .then_some(index)
        })
        .collect::<Vec<_>>();
    let pattern = RegexBuilder::new(reference_regex)
        .case_insensitive(true)
        .build()
        .map_err(|source| {
            invalid_input(format!(
                "invalid IRS reference regex `{reference_regex}`: {source}"
            ))
        })?;
    let mut samples = Vec::new();
    for row in 0..raw.row_count() {
        if scan_cols
            .iter()
            .any(|&column| pattern.is_match(raw.cell(row, column)))
        {
            samples.push(raw.cell(row, sample_col));
        }
    }
    Ok(sorted_unique(samples.into_iter()))
}

/// Detect reference samples for ratio quantification in priority order:
///   1. repeated `--irs-reference-sample`,
///   2. `--irs-sdrf-column` with `--irs-sdrf-value`,
///   3. an explicitly changed reference regex,
///   4. `characteristics[pooled sample]` autodetection,
///   5. the default regex across every factor/characteristic column.
///
/// Returns the samples and, for messages, what selected them.
fn resolve_ratio_reference_samples(
    sdrf: &SdrfTable,
    raw: &SdrfRawTable,
    config: &IrsConfig,
    plexes: &RunPlexes,
) -> Result<(HashSet<(String, u32)>, String)> {
    if config.reference_samples.is_none()
        && let (Some(column), Some(values)) = (&config.sdrf_column, &config.sdrf_values)
    {
        let samples = detect_reference_rows_by_sdrf_column(raw, column, values)?
            .into_iter()
            .map(|row| &sdrf.records()[row])
            .filter_map(|record| {
                Some((
                    record.sample_accession.clone(),
                    plexes.plex_of_record(record)?,
                ))
            })
            .collect();
        return Ok((
            samples,
            format!("--irs-sdrf-value in SDRF column `{column}`"),
        ));
    }

    let (names, source) = resolve_ratio_reference_names(sdrf, raw, config)?;
    if names.is_empty() {
        return Err(invalid_input(
            "Ratio quantification requires reference samples; repeat --irs-reference-sample or mark references in SDRF",
        ));
    }
    if config.reference_samples.is_some() {
        validate_reference_samples(sdrf, &names)?;
    }
    let samples = sdrf
        .records()
        .iter()
        .filter(|record| names.binary_search(&record.sample_accession).is_ok())
        .filter_map(|record| {
            Some((
                record.sample_accession.clone(),
                plexes.plex_of_record(record)?,
            ))
        })
        .collect();
    Ok((samples, source))
}

fn resolve_ratio_reference_names(
    sdrf: &SdrfTable,
    raw: &SdrfRawTable,
    config: &IrsConfig,
) -> Result<(Vec<String>, String)> {
    if let Some(samples) = &config.reference_samples {
        return Ok((
            sorted_unique(samples.iter().map(String::as_str)),
            "--irs-reference-sample".to_owned(),
        ));
    }
    let regex = config.reference_regex.as_str();
    if regex != DEFAULT_REFERENCE_REGEX {
        return Ok((
            detect_reference_samples(raw, regex)?,
            format!("--irs-reference-regex `{regex}`"),
        ));
    }
    let pooled = detect_pooled_reference_samples(sdrf);
    if !pooled.is_empty() {
        return Ok((
            pooled,
            "SDRF column `characteristics[pooled sample]`".to_owned(),
        ));
    }
    Ok((
        detect_reference_samples(raw, DEFAULT_REFERENCE_REGEX)?,
        format!(
            "the default pattern `{DEFAULT_REFERENCE_REGEX}` over the SDRF factor value and characteristics columns"
        ),
    ))
}

/// An SDRF sample is a reference channel
/// when its `characteristics[pooled sample]` value is `pooled` or begins with
/// `SN=` (a pooled-member list). Returns an empty vector when the column is
/// absent or no sample qualifies, so callers fall through to other detectors.
fn detect_pooled_reference_samples(sdrf: &SdrfTable) -> Vec<String> {
    let mut samples = sdrf
        .records()
        .iter()
        .filter(|record| {
            record.pooled_sample.as_deref().is_some_and(|value| {
                let value = value.trim().to_ascii_lowercase();
                value == "pooled" || value.starts_with("sn=")
            })
        })
        .map(|record| record.sample_accession.clone())
        .collect::<Vec<_>>();
    samples.sort();
    samples.dedup();
    samples
}

pub(crate) fn resolve_irs_reference_samples(
    sdrf: &SdrfTable,
    raw: &SdrfRawTable,
    config: &IrsConfig,
) -> Result<Vec<String>> {
    if let Some(samples) = &config.reference_samples {
        return Ok(sorted_unique(samples.iter().map(String::as_str)));
    }

    if let (Some(column), Some(values)) = (&config.sdrf_column, &config.sdrf_values) {
        let sample_col = raw.column_index("source name").ok_or_else(|| {
            invalid_input("SDRF reference detection requires a `source name` column")
        })?;
        let rows = detect_reference_rows_by_sdrf_column(raw, column, values)?;
        return Ok(sorted_unique(
            rows.into_iter().map(|row| raw.cell(row, sample_col)),
        ));
    }
    if config.reference_regex != DEFAULT_REFERENCE_REGEX {
        return detect_reference_samples(raw, &config.reference_regex);
    }
    let pooled = detect_pooled_reference_samples(sdrf);
    if !pooled.is_empty() {
        return Ok(pooled);
    }
    detect_reference_samples(raw, DEFAULT_REFERENCE_REGEX)
}

fn detect_reference_rows_by_sdrf_column(
    raw: &SdrfRawTable,
    column: &str,
    values: &[String],
) -> Result<Vec<usize>> {
    let accepted = values
        .iter()
        .filter_map(|value| ReferenceValue::parse(value))
        .collect::<Vec<_>>();
    let requested = column.trim().to_ascii_lowercase();
    let value_col = raw.column_index(&requested).ok_or_else(|| {
        invalid_input(format!(
            "IRS SDRF column `{column}` was not found; available columns: {}",
            raw.headers().join(", ")
        ))
    })?;
    let rows = (0..raw.row_count())
        .filter(|&row| {
            let cell = raw.cell(row, value_col);
            accepted.iter().any(|value| value.matches(cell))
        })
        .collect::<Vec<_>>();
    if rows.is_empty() {
        let present = sorted_unique((0..raw.row_count()).map(|row| raw.cell(row, value_col)));
        return Err(invalid_input(format!(
            "--irs-sdrf-value {} matched no row of SDRF column `{column}`; its values are: {}",
            values
                .iter()
                .map(|value| format!("`{}`", value.trim()))
                .collect::<Vec<_>>()
                .join(", "),
            present.join(", ")
        )));
    }
    Ok(rows)
}

/// A requested `--irs-sdrf-value`.
enum ReferenceValue {
    /// A plain name, such as `SILAC light`: it matches a cell with that
    /// `NT=` name, or with that whole value.
    Name(String),
    /// `key=value` parts, such as `NT=SILAC light;AC=PRIDE:0000326`: they
    /// match a cell that has all of them, in any order.
    Term(BTreeSet<(String, String)>),
}

impl ReferenceValue {
    /// `None` for a blank value.
    fn parse(value: &str) -> Option<Self> {
        if value.contains('=') {
            let parts = ontology_parts(value);
            (!parts.is_empty()).then_some(Self::Term(parts))
        } else {
            let name = value.trim().to_ascii_lowercase();
            (!name.is_empty()).then_some(Self::Name(name))
        }
    }

    fn matches(&self, cell: &str) -> bool {
        match self {
            Self::Name(name) => sdrf_value_key(cell) == *name,
            Self::Term(parts) => parts.is_subset(&ontology_parts(cell)),
        }
    }
}

/// The `key=value` parts of an ontology term, keys and values trimmed and
/// lower-cased; parts without `=` are left out.
fn ontology_parts(value: &str) -> BTreeSet<(String, String)> {
    value
        .split(';')
        .filter_map(|part| part.split_once('='))
        .map(|(key, value)| {
            (
                key.trim().to_ascii_lowercase(),
                value.trim().to_ascii_lowercase(),
            )
        })
        .filter(|(key, value)| !key.is_empty() && !value.is_empty())
        .collect()
}

/// Comparison key of an SDRF cell: trimmed and lower-cased, and for an
/// ontology term such as `AC=MS:1002038;NT=SILAC light` (the usual
/// `comment[label]` form) its `NT=` name, with the `NT=` marker in any case.
fn sdrf_value_key(value: &str) -> String {
    let value = value.trim();
    value
        .split(';')
        .map(str::trim)
        .find_map(|part| {
            part.get(..3)
                .filter(|marker| marker.eq_ignore_ascii_case("nt="))
                .map(|_| &part[3..])
        })
        .unwrap_or(value)
        .trim()
        .to_ascii_lowercase()
}

fn sorted_unique<'a>(values: impl Iterator<Item = &'a str>) -> Vec<String> {
    let mut values = values
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(ToOwned::to_owned)
        .collect::<Vec<_>>();
    values.sort();
    values.dedup();
    values
}

/// One intensity per (protein, peptide, precursor, sample, plex): the merge of
/// its PSMs over the fractions of the plex.
fn average_ratio_fractions(
    records: &[RatioPsm],
    fraction_merge: RatioFractionMerge,
) -> Vec<RatioMeasurement> {
    let mut grouped = HashMap::<RatioPsmKey, Vec<f64>>::new();
    for record in records {
        grouped
            .entry(record.key())
            .or_default()
            .push(record.intensity);
    }
    grouped
        .into_iter()
        .filter_map(|((protein, peptide, precursor, sample, plex), values)| {
            merge_ratio_values(values, fraction_merge)
                .map(|intensity| (protein, peptide, precursor, sample, plex, intensity))
        })
        .collect()
}

fn merge_ratio_values(mut values: Vec<f64>, fraction_merge: RatioFractionMerge) -> Option<f64> {
    values.retain(|&value| usable_ratio_intensity(value));
    if values.is_empty() {
        return None;
    }
    match fraction_merge {
        RatioFractionMerge::Mean => Some(values.iter().sum::<f64>() / values.len() as f64),
        RatioFractionMerge::Max => values.into_iter().max_by(f64::total_cmp),
    }
}

fn usable_ratio_intensity(value: f64) -> bool {
    value.is_finite() && value > 0.0
}

fn ratio_reference_intensities(
    averaged: &[RatioMeasurement],
    references: &HashSet<(SampleId, u32)>,
) -> HashMap<PlexPrecursorKey, f64> {
    let mut grouped = HashMap::<PlexPrecursorKey, Vec<f64>>::new();
    for (protein, _, precursor, sample, plex, intensity) in averaged {
        if references.contains(&(*sample, *plex)) {
            grouped
                .entry((*protein, *precursor, *plex))
                .or_default()
                .push(*intensity);
        }
    }
    grouped
        .into_iter()
        .filter_map(|(key, values)| mean_finite(values).map(|value| (key, value)))
        .collect()
}

/// (protein, peptide, precursor, sample, plex, intensity).
type RatioMeasurement = (ProteinId, PeptideId, PeptideId, SampleId, u32, f64);

/// A (protein, precursor, plex) key.
type PlexPrecursorKey = (ProteinId, PeptideId, u32);

/// The log2 ratios of each (protein, peptide, sample, plex) to the plex
/// reference, one per precursor.
fn ratio_peptide_log2_ratios(
    averaged: &[RatioMeasurement],
    references: &HashSet<(SampleId, u32)>,
    reference_intensity: &HashMap<PlexPrecursorKey, f64>,
) -> HashMap<PlexPeptideKey, Vec<f64>> {
    let mut ratios = HashMap::<PlexPeptideKey, Vec<f64>>::new();
    for (protein, peptide, precursor, sample, plex, intensity) in averaged {
        if references.contains(&(*sample, *plex)) {
            continue;
        }
        let Some(reference) = reference_intensity.get(&(*protein, *precursor, *plex)) else {
            continue;
        };
        if *intensity > 0.0 && *reference > 0.0 {
            let ratio = (*intensity / *reference).log2();
            if ratio.is_finite() {
                ratios
                    .entry((*protein, *peptide, *sample, *plex))
                    .or_default()
                    .push(ratio);
            }
        }
    }
    ratios
}

fn ratio_protein_medians(
    peptide_ratios: HashMap<(ProteinId, PeptideId, SampleId), f64>,
    min_unique_peptides: usize,
) -> HashMap<CellKey, f64> {
    let mut protein_ratios = HashMap::<CellKey, Vec<f64>>::new();
    for ((protein, _, sample), ratio) in peptide_ratios {
        protein_ratios
            .entry(CellKey { protein, sample })
            .or_default()
            .push(ratio);
    }
    protein_ratios
        .into_iter()
        .filter(|(_, ratios)| ratios.len() >= min_unique_peptides)
        .filter_map(|(cell, mut ratios)| median_finite(&mut ratios).map(|value| (cell, value)))
        .collect()
}

fn mean_finite(mut values: Vec<f64>) -> Option<f64> {
    values.retain(|value| value.is_finite() && *value > 0.0);
    // The values arrive in HashMap order; add them in value order so the sum
    // is the same in every process.
    values.sort_unstable_by(f64::total_cmp);
    (!values.is_empty()).then(|| values.iter().sum::<f64>() / values.len() as f64)
}
