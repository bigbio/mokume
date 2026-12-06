use crate::aggregation::{
    AggregationMeasurement, RatioAggregation, RatioFractionMerge, RatioNormalization, RatioPsm,
};
use crate::plex::{derive_sample_plexes, plex_of};
use crate::state::CellKey;
use crate::{
    BTreeMap, DEFAULT_REFERENCE_REGEX, FeatureToProteinsConfig, HashMap, HashSet, IrsConfig,
    IrsMissingReference, MokumeError, PeptideId, ProteinId, RegexBuilder, Result, SampleId,
    SdrfRawTable, SdrfTable, invalid_input, median_finite, warn,
};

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
        let (reference_samples, reference_source) =
            resolve_ratio_reference_samples(sdrf, raw_sdrf, config)?;
        if reference_samples.is_empty() {
            return Err(invalid_input(
                "Ratio quantification requires reference samples; repeat --irs-reference-sample or mark references in SDRF",
            ));
        }
        let sample_to_plex =
            derive_sample_plexes(sdrf, Some(raw_sdrf), config.irs.plex_column.as_deref())?.0;
        validate_reference_samples(sdrf, &reference_samples)?;
        Ok(Self {
            records: Vec::new(),
            sample_names: HashMap::new(),
            reference_samples: reference_samples.into_iter().collect(),
            reference_source,
            drop_plexes_without_reference: config.irs.missing_reference
                == IrsMissingReference::Drop,
            sample_to_plex,
            fraction_merge: parse_ratio_fraction_merge(&config.ratio.fraction_merge)?,
            normalization: parse_ratio_normalization(&config.ratio.normalization)?,
            min_unique_peptides: config.filtering.min_unique_peptides,
            peptide_ratios: HashMap::new(),
        })
    }

    pub(crate) fn push(&mut self, measurement: AggregationMeasurement<'_>) {
        self.sample_names
            .entry(measurement.sample)
            .or_insert_with(|| measurement.sample_name.to_owned());
        self.records.push(RatioPsm {
            protein: measurement.protein,
            peptide: measurement.peptide,
            charge: measurement.charge,
            sample: measurement.sample,
            intensity: measurement.intensity,
        });
    }

    /// The median peptide ratio of each (protein, sample) with at least
    /// `min_unique_peptides` peptides that have a ratio.
    ///
    /// Fails when the measured samples cannot all get a ratio; see
    /// [`validate_plex_references`].
    pub(crate) fn finalize(mut self) -> Result<HashMap<CellKey, f64>> {
        validate_plex_references(
            MeasuredPlexes::new(
                &self.sample_to_plex,
                &self.reference_samples,
                self.sample_names.values().map(String::as_str),
            ),
            &self.reference_source,
            self.drop_plexes_without_reference,
        )?;
        self.settle();
        Ok(ratio_protein_medians(
            self.peptide_ratios,
            self.min_unique_peptides,
        ))
    }

    /// Peptides with a ratio per (protein, sample): the peptides the protein
    /// ratio is the median of.
    pub(crate) fn peptide_counts(&mut self) -> HashMap<CellKey, usize> {
        self.settle();
        let mut counts = HashMap::new();
        for &(protein, _, sample) in self.peptide_ratios.keys() {
            *counts.entry(CellKey { protein, sample }).or_insert(0) += 1;
        }
        counts
    }

    /// Reduce the buffered PSMs to one median log2 ratio per (protein, peptide,
    /// sample). A peptide has a ratio in a sample when one of its PSMs has a
    /// positive intensity there and in the plex reference.
    fn settle(&mut self) {
        let records = std::mem::take(&mut self.records);
        let averaged = average_ratio_fractions(&records, self.fraction_merge);
        let reference_intensity = ratio_reference_intensities(
            &averaged,
            &self.sample_names,
            &self.reference_samples,
            &self.sample_to_plex,
        );
        let peptide_ratios = ratio_peptide_log2_ratios(&averaged, self, &reference_intensity);
        let mut peptide_ratios = peptide_ratios
            .into_iter()
            .filter_map(|(key, mut ratios)| median_finite(&mut ratios).map(|ratio| (key, ratio)))
            .collect::<HashMap<_, _>>();
        if self.normalization == RatioNormalization::Median {
            centre_sample_medians(&mut peptide_ratios);
        }
        self.peptide_ratios.extend(peptide_ratios);
    }
}

/// Subtract from each peptide ratio the median peptide ratio of its sample.
fn centre_sample_medians(peptide_ratios: &mut HashMap<(ProteinId, PeptideId, SampleId), f64>) {
    let mut by_sample = HashMap::<SampleId, Vec<f64>>::new();
    for (&(_, _, sample), &ratio) in peptide_ratios.iter() {
        by_sample.entry(sample).or_default().push(ratio);
    }
    let medians = by_sample
        .into_iter()
        .filter_map(|(sample, mut ratios)| median_finite(&mut ratios).map(|m| (sample, m)))
        .collect::<HashMap<_, _>>();
    for (&(_, _, sample), ratio) in peptide_ratios.iter_mut() {
        if let Some(median) = medians.get(&sample) {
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

/// The samples with data, grouped by plex.
#[derive(Default)]
struct MeasuredPlexes<'a> {
    /// Plexes that hold a reference sample with data.
    referenced: HashSet<&'a str>,
    /// Reference samples with data.
    references: Vec<&'a str>,
    /// The other samples with data, by plex.
    samples: BTreeMap<&'a str, Vec<&'a str>>,
    /// Samples with data that have no plex.
    without_plex: Vec<&'a str>,
}

impl<'a> MeasuredPlexes<'a> {
    fn new(
        sample_to_plex: &'a HashMap<String, String>,
        reference_samples: &HashSet<String>,
        measured_samples: impl Iterator<Item = &'a str>,
    ) -> Self {
        let mut measured = Self::default();
        for sample in measured_samples {
            let Some(plex) = sample_to_plex.get(sample) else {
                measured.without_plex.push(sample);
                continue;
            };
            if reference_samples.contains(sample) {
                measured.referenced.insert(plex.as_str());
                measured.references.push(sample);
            } else {
                measured
                    .samples
                    .entry(plex.as_str())
                    .or_default()
                    .push(sample);
            }
        }
        measured
    }

    /// The plexes without a measured reference sample, each with its samples.
    fn plexes_without_reference(&self) -> String {
        self.samples
            .iter()
            .filter(|(plex, _)| !self.referenced.contains(*plex))
            .map(|(plex, samples)| {
                let mut samples = samples.clone();
                samples.sort_unstable();
                format!("`{plex}` ({})", samples.join(", "))
            })
            .collect::<Vec<_>>()
            .join("; ")
    }

    /// Whether a plex holds a sample and a reference sample with data.
    fn has_ratio(&self) -> bool {
        self.samples
            .keys()
            .any(|plex| self.referenced.contains(plex))
    }
}

/// Every measured sample must have a plex, at least one measured sample must
/// not be a reference, and every plex with measured samples must hold a
/// measured reference sample; otherwise samples would be divided by another
/// plex's reference, get no ratio, or leave an empty matrix.
///
/// With `drop_without_reference`, the samples of a plex without a measured
/// reference are left out with a warning, as long as another plex has a ratio.
/// Plexes of SDRF rows without data are not checked.
fn validate_plex_references(
    mut measured: MeasuredPlexes<'_>,
    reference_source: &str,
    drop_without_reference: bool,
) -> Result<()> {
    if !measured.without_plex.is_empty() {
        return Err(invalid_input(format!(
            "Ratio sample {} has data but no plex; give it a value in the --irs-plex-column column",
            quoted_samples(&mut measured.without_plex)
        )));
    }
    if measured.samples.is_empty() {
        if measured.references.is_empty() {
            return Ok(());
        }
        return Err(invalid_input(format!(
            "Ratio quantification has no sample to quantify: every sample with data is a reference sample ({}), selected by {reference_source}",
            quoted_samples(&mut measured.references)
        )));
    }
    let without_reference = measured.plexes_without_reference();
    if without_reference.is_empty() {
        return Ok(());
    }
    if !drop_without_reference {
        return Err(invalid_input(format!(
            "Ratio quantification needs a reference sample with data in every plex; none in {without_reference}; --irs-missing-reference drop leaves these samples out"
        )));
    }
    if !measured.has_ratio() {
        return Err(invalid_input(format!(
            "Ratio quantification has no sample to quantify: no plex has a sample and a reference sample with data; plexes without reference: {without_reference}"
        )));
    }
    warn!(
        plexes = %without_reference,
        "Ratio left out the samples of plexes without a reference sample with data"
    );
    Ok(())
}

/// How many sample names an error message lists before it gives a count.
const LISTED_SAMPLES: usize = 10;

/// The sorted sample names in backticks, the first `LISTED_SAMPLES` of them.
fn quoted_samples(samples: &mut [&str]) -> String {
    samples.sort_unstable();
    let mut names = samples
        .iter()
        .take(LISTED_SAMPLES)
        .map(|sample| format!("`{sample}`"))
        .collect::<Vec<_>>();
    if samples.len() > LISTED_SAMPLES {
        names.push(format!("and {} more", samples.len() - LISTED_SAMPLES));
    }
    names.join(", ")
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

/// Detect reference samples for ratio quantification, mirroring Python's
/// `LoadingStage.load_for_ratio` priority:
///   1. repeated `--irs-reference-sample`,
///   2. `--irs-sdrf-column` with `--irs-sdrf-value` (Rust only),
///   3. an explicitly changed reference regex,
///   4. `characteristics[pooled sample]` autodetection,
///   5. the default regex across every factor/characteristic column.
///
/// Returns the samples and, for messages, what selected them.
fn resolve_ratio_reference_samples(
    sdrf: &SdrfTable,
    raw: &SdrfRawTable,
    config: &FeatureToProteinsConfig,
) -> Result<(Vec<String>, String)> {
    if let Some(samples) = &config.irs.reference_samples {
        return Ok((
            sorted_unique(samples.iter().map(String::as_str)),
            "--irs-reference-sample".to_owned(),
        ));
    }
    if let (Some(column), Some(values)) = (&config.irs.sdrf_column, &config.irs.sdrf_values) {
        return Ok((
            detect_reference_samples_by_sdrf_column(raw, column, values)?,
            format!("--irs-sdrf-value in SDRF column `{column}`"),
        ));
    }
    let regex = config.irs.reference_regex.as_str();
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

/// Reproduce Python's `detect_pooled_from_sdrf`: a sample is a reference channel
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
        return detect_reference_samples_by_sdrf_column(raw, column, values);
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

fn detect_reference_samples_by_sdrf_column(
    raw: &SdrfRawTable,
    column: &str,
    values: &[String],
) -> Result<Vec<String>> {
    let accepted = values
        .iter()
        .map(|value| sdrf_value_key(value))
        .filter(|value| !value.is_empty())
        .collect::<HashSet<_>>();
    let requested = column.trim().to_ascii_lowercase();
    let value_col = raw.column_index(&requested).ok_or_else(|| {
        invalid_input(format!(
            "IRS SDRF column `{column}` was not found; available columns: {}",
            raw.headers().join(", ")
        ))
    })?;
    let sample_col = raw
        .column_index("source name")
        .ok_or_else(|| invalid_input("SDRF reference detection requires a `source name` column"))?;
    let samples = (0..raw.row_count())
        .filter(|&row| accepted.contains(&sdrf_value_key(raw.cell(row, value_col))))
        .map(|row| raw.cell(row, sample_col))
        .collect::<Vec<_>>();
    if samples.is_empty() {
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
    Ok(sorted_unique(samples.into_iter()))
}

/// Comparison key of an SDRF cell or a requested value: trimmed and lower-cased,
/// and for an ontology term such as `AC=MS:1002038;NT=SILAC light` (the usual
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

fn average_ratio_fractions(
    records: &[RatioPsm],
    fraction_merge: RatioFractionMerge,
) -> Vec<(ProteinId, PeptideId, i32, SampleId, f64)> {
    let mut grouped = HashMap::<(ProteinId, PeptideId, i32, SampleId), Vec<f64>>::new();
    for record in records {
        grouped
            .entry((record.protein, record.peptide, record.charge, record.sample))
            .or_default()
            .push(record.intensity);
    }
    grouped
        .into_iter()
        .filter_map(|((protein, peptide, charge, sample), values)| {
            merge_ratio_values(values, fraction_merge)
                .map(|intensity| (protein, peptide, charge, sample, intensity))
        })
        .collect()
}

fn merge_ratio_values(mut values: Vec<f64>, fraction_merge: RatioFractionMerge) -> Option<f64> {
    values.retain(|value| value.is_finite() && *value > 0.0);
    if values.is_empty() {
        return None;
    }
    match fraction_merge {
        RatioFractionMerge::Mean => Some(values.iter().sum::<f64>() / values.len() as f64),
        RatioFractionMerge::Max => values.into_iter().max_by(f64::total_cmp),
    }
}

fn ratio_reference_intensities(
    averaged: &[(ProteinId, PeptideId, i32, SampleId, f64)],
    sample_names: &HashMap<SampleId, String>,
    reference_samples: &HashSet<String>,
    sample_to_plex: &HashMap<String, String>,
) -> HashMap<(ProteinId, PeptideId, i32, String), f64> {
    let mut grouped = HashMap::<(ProteinId, PeptideId, i32, String), Vec<f64>>::new();
    for (protein, peptide, charge, sample, intensity) in averaged {
        let Some(sample_name) = sample_names.get(sample) else {
            continue;
        };
        if reference_samples.contains(sample_name) {
            grouped
                .entry((
                    *protein,
                    *peptide,
                    *charge,
                    plex_of(sample_to_plex, sample_name),
                ))
                .or_default()
                .push(*intensity);
        }
    }
    grouped
        .into_iter()
        .filter_map(|(key, values)| mean_finite(values).map(|value| (key, value)))
        .collect()
}

type RatioMeasurement = (ProteinId, PeptideId, i32, SampleId, f64);

fn ratio_peptide_log2_ratios(
    averaged: &[RatioMeasurement],
    aggregation: &RatioAggregation,
    reference_intensity: &HashMap<(ProteinId, PeptideId, i32, String), f64>,
) -> HashMap<(ProteinId, PeptideId, SampleId), Vec<f64>> {
    let mut ratios = HashMap::<(ProteinId, PeptideId, SampleId), Vec<f64>>::new();
    for (protein, peptide, charge, sample, intensity) in averaged {
        let Some(sample_name) = aggregation.sample_names.get(sample) else {
            continue;
        };
        if aggregation.reference_samples.contains(sample_name) {
            continue;
        }
        let plex = plex_of(&aggregation.sample_to_plex, sample_name);
        let Some(reference) = reference_intensity.get(&(*protein, *peptide, *charge, plex)) else {
            continue;
        };
        if *intensity > 0.0 && *reference > 0.0 {
            let ratio = (*intensity / *reference).log2();
            if ratio.is_finite() {
                ratios
                    .entry((*protein, *peptide, *sample))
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
    (!values.is_empty()).then(|| values.iter().sum::<f64>() / values.len() as f64)
}
