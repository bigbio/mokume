use crate::accessions::{matches_sql_contaminant, sdrf_record};
use crate::qpx_stream::stream_qpx_features;
use crate::{
    BTreeMap, HashMap, IrsChannelConfig, IrsScope, IrsStat, MemoryPlan, MokumeError,
    NamedScoreFilterConfig, Path, QpxFeatureRecord, Regex, Result, SdrfLookupCache, SdrfRawTable,
    SdrfTable, mean_positive, median,
};

/// Mixture key: the first underscore-delimited token of the sample accession.
/// Without an SDRF, the sample accession is the run file name.
pub(crate) fn irs_mixture_first_token(value: &str) -> &str {
    value.split('_').next().unwrap_or(value)
}

/// Compute one IRS scale per run from reference-channel intensities.
/// Keep finite positive intensities and apply the enabled contaminant
/// and minimum-intensity filters. Summarize each run with the chosen
/// statistic, then compute scales for the selected `irs.scope`.
///
/// `by_mixture` and `two_stage` group runs by the first underscore-delimited
/// token of the SDRF source name, or the run name without an SDRF.
///
/// Returns the `run_file_name -> scale` map. Run identity is the correct plex
/// key: unlike a technical-replicate number, it is stable for arbitrary file
/// names and cannot collide when the same replicate number occurs in multiple
/// mixtures. An empty map means no valid scale could be computed; the command
/// layer turns that into an explicit input error.
pub(crate) fn collect_irs_scale(
    parquet: &Path,
    irs: &IrsChannelConfig,
    sdrf: Option<&SdrfTable>,
    remove_contaminants: bool,
    contaminant_patterns: &[String],
    min_intensity: f64,
    named_score: Option<&NamedScoreFilterConfig>,
) -> Result<HashMap<String, f64>> {
    let runs = buffer_irs_runs(
        parquet,
        irs,
        sdrf,
        remove_contaminants,
        contaminant_patterns,
        min_intensity,
        named_score,
    )?;

    // Collapse each run's buffered intensities into one `irs_value`, then
    // derive the scale under `irs.scope`. Collect into a `BTreeMap` keyed by run
    // name so the runs are visited in a stable (sorted) order.
    let per_run: Vec<(String, String, Vec<f64>)> = runs
        .into_iter()
        .map(|(run_name, buffer)| (run_name, (buffer.mixture, buffer.intensities)))
        .collect::<BTreeMap<_, _>>()
        .into_iter()
        .map(|(run_name, (mixture, intensities))| (run_name, mixture, intensities))
        .collect();
    Ok(match irs.scope {
        IrsScope::Global => {
            let runs = per_run
                .into_iter()
                .map(|(run, _mixture, intensities)| (run, intensities))
                .collect();
            irs_global_scale_from_runs(runs, irs.stat)
        }
        IrsScope::ByMixture => irs_by_mixture_scale_from_runs(per_run, irs.stat),
        IrsScope::TwoStage => irs_two_stage_scale_from_runs(per_run, irs.stat),
    })
}

struct RunBuffer {
    mixture: String,
    intensities: Vec<f64>,
}

// Per run, buffer the reference-channel intensities and remember the mixture
// used by the non-global scopes.
fn buffer_irs_runs(
    parquet: &Path,
    irs: &IrsChannelConfig,
    sdrf: Option<&SdrfTable>,
    remove_contaminants: bool,
    contaminant_patterns: &[String],
    min_intensity: f64,
    named_score: Option<&NamedScoreFilterConfig>,
) -> Result<HashMap<String, RunBuffer>> {
    let mut runs: HashMap<String, RunBuffer> = HashMap::new();
    let mut sdrf_lookup = sdrf.map(SdrfLookupCache::new);
    stream_qpx_features(parquet, &MemoryPlan::unlimited(), named_score, |feature| {
        if !is_irs_reference_feature(
            &feature,
            &irs.channel,
            remove_contaminants,
            contaminant_patterns,
            min_intensity,
        ) {
            return Ok(());
        }
        let sdrf_record = sdrf_record(&feature, sdrf_lookup.as_mut())?;
        let sample_accession = sdrf_record.map_or(feature.run_file_name.as_str(), |record| {
            record.sample_accession.as_str()
        });
        runs.entry(feature.run_file_name.clone())
            .or_insert_with(|| {
                // With an SDRF, the sample accession comes from the matching
                // run and raw label. Unmatched entries fail at lookup.
                RunBuffer {
                    mixture: irs_mixture_first_token(sample_accession).to_owned(),
                    intensities: Vec::new(),
                }
            })
            .intensities
            .push(feature.intensity);
        Ok(())
    })?;

    Ok(runs)
}

fn is_irs_reference_feature(
    feature: &QpxFeatureRecord,
    channel: &str,
    remove_contaminants: bool,
    contaminant_patterns: &[String],
    min_intensity: f64,
) -> bool {
    // Match the raw feature label before reformatting.
    if feature.label.as_deref() != Some(channel) {
        return false;
    }
    if !(feature.intensity.is_finite() && feature.intensity > 0.0) {
        return false;
    }
    if min_intensity > 0.0 && feature.intensity < min_intensity {
        return false;
    }
    // Use the same contaminant matching on raw accessions as the median
    // pre-pass.
    if remove_contaminants
        && matches_sql_contaminant(&feature.protein_accessions, contaminant_patterns)
    {
        return false;
    }
    true
}

/// Global-scope IRS. Given each run's `(run identity,
/// reference-channel intensities)` in a stable order, collapse to one
/// `irs_value` per run via `stat`, drop non-positive `irs_value`s, take the
/// global center via the same `stat`, and return `scale[run] = center /
/// irs_value`. Returns an empty map when nothing positive survives.
pub(crate) fn irs_global_scale_from_runs(
    per_run: Vec<(String, Vec<f64>)>,
    stat: IrsStat,
) -> HashMap<String, f64> {
    let aggregate = |values: &mut Vec<f64>| match stat {
        IrsStat::Median => median(values),
        IrsStat::Mean => mean_positive(values),
    };
    let mut irs_values: Vec<(String, f64)> = Vec::new();
    for (run, mut intensities) in per_run {
        // `irs_df = irs_df[irs_df["irs_value"] > 0]` drops non-positive centers.
        if let Some(irs_value) = aggregate(&mut intensities)
            && irs_value > 0.0
        {
            irs_values.push((run, irs_value));
        }
    }
    if irs_values.is_empty() {
        return HashMap::new();
    }
    let mut centers: Vec<f64> = irs_values.iter().map(|(_, value)| *value).collect();
    let Some(global_center) = aggregate(&mut centers) else {
        return HashMap::new();
    };
    let mut scale_by_run: HashMap<String, f64> = HashMap::new();
    for (run, irs_value) in irs_values {
        scale_by_run.insert(run, global_center / irs_value);
    }
    scale_by_run
}

/// Collapse each run's buffered reference-channel intensities into a single
/// `irs_value`. Keep runs with a positive center in input order, returning
/// `(run identity, mixture, irs_value)` for each.
fn irs_values_per_run(
    per_run: Vec<(String, String, Vec<f64>)>,
    stat: IrsStat,
) -> Vec<(String, String, f64)> {
    let aggregate = |values: &mut Vec<f64>| match stat {
        IrsStat::Median => median(values),
        IrsStat::Mean => mean_positive(values),
    };
    let mut out = Vec::with_capacity(per_run.len());
    for (run, mixture, mut intensities) in per_run {
        if let Some(irs_value) = aggregate(&mut intensities)
            && irs_value > 0.0
        {
            out.push((run, mixture, irs_value));
        }
    }
    out
}

/// Per-mixture center over the surviving runs' IRS values.
fn irs_mixture_centers(
    irs_values: &[(String, String, f64)],
    stat: IrsStat,
) -> HashMap<String, f64> {
    let mut by_mixture: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    for (_, mixture, irs_value) in irs_values {
        by_mixture
            .entry(mixture.clone())
            .or_default()
            .push(*irs_value);
    }
    let mut centers: HashMap<String, f64> = HashMap::new();
    for (mixture, mut values) in by_mixture {
        let center = match stat {
            IrsStat::Median => median(&mut values),
            IrsStat::Mean => mean_positive(&values),
        };
        if let Some(center) = center {
            centers.insert(mixture, center);
        }
    }
    centers
}

/// For each surviving run in `by_mixture` scope, `scale = mixture_center /
/// irs_value`, where `mixture_center` is the `stat` over that mixture's
/// `irs_value`s. Returns an empty map when no run survives the positive-
/// `irs_value` filter.
pub(crate) fn irs_by_mixture_scale_from_runs(
    per_run: Vec<(String, String, Vec<f64>)>,
    stat: IrsStat,
) -> HashMap<String, f64> {
    let irs_values = irs_values_per_run(per_run, stat);
    if irs_values.is_empty() {
        return HashMap::new();
    }
    let centers = irs_mixture_centers(&irs_values, stat);
    let mut scale_by_run: HashMap<String, f64> = HashMap::new();
    for (run, mixture, irs_value) in irs_values {
        if let Some(&mixture_center) = centers.get(&mixture) {
            scale_by_run.insert(run, mixture_center / irs_value);
        }
    }
    scale_by_run
}

/// Two-stage IRS. The first factor scales each run to its mixture's center.
/// The second factor scales each mixture to a global center computed over
/// one center per mixture. Multiply the two factors in that order.
/// Returns an empty map when no global center can be computed.
pub(crate) fn irs_two_stage_scale_from_runs(
    per_run: Vec<(String, String, Vec<f64>)>,
    stat: IrsStat,
) -> HashMap<String, f64> {
    let irs_values = irs_values_per_run(per_run, stat);
    if irs_values.is_empty() {
        return HashMap::new();
    }
    let centers = irs_mixture_centers(&irs_values, stat);
    // Give each mixture equal weight in the global center.
    let mut distinct_centers: Vec<f64> = centers.values().copied().collect();
    let global_center = match stat {
        IrsStat::Median => median(&mut distinct_centers),
        IrsStat::Mean => mean_positive(&distinct_centers),
    };
    let Some(global_center) = global_center else {
        return HashMap::new();
    };
    let mut scale_by_run: HashMap<String, f64> = HashMap::new();
    for (run, mixture, irs_value) in irs_values {
        if let Some(&mixture_center) = centers.get(&mixture) {
            let stage1 = mixture_center / irs_value;
            let stage2 = global_center / mixture_center;
            scale_by_run.insert(run, stage1 * stage2);
        }
    }
    scale_by_run
}

/// Resolve the IRS channel from SDRF rows whose `source name` matches the
/// case-insensitive autodetection regex. Choose the most frequent nonempty
/// `comment[label]`, breaking ties by lexical order.
///
/// Return `Ok(None)` if either column is absent or there is no matching
/// nonempty label. An invalid regex returns `InvalidInput`.
pub fn resolve_irs_autodetect_channel(
    sdrf_path: &Path,
    autodetect_regex: &str,
) -> Result<Option<String>> {
    let table = SdrfRawTable::from_path(sdrf_path)?;
    // `load_sdrf` lowercases headers, so the canonical column names match.
    let (Some(source_col), Some(label_col)) = (
        table.column_index("source name"),
        table.column_index("comment[label]"),
    ) else {
        return Ok(None);
    };
    let regex = Regex::new(&format!("(?i){autodetect_regex}")).map_err(|source| {
        MokumeError::InvalidInput {
            message: format!("invalid --irs_autodetect_regex `{autodetect_regex}`: {source}"),
        }
    })?;
    // A `BTreeMap` visits labels in lexical order for the tie-break.
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for row in 0..table.row_count() {
        if regex.is_match(table.cell(row, source_col)) {
            let label = table.cell(row, label_col);
            if !label.is_empty() {
                *counts.entry(label.to_owned()).or_insert(0) += 1;
            }
        }
    }
    // Keep the first maximum to select the smallest label in a tie.
    let mut best: Option<(String, usize)> = None;
    for (label, count) in counts {
        if best
            .as_ref()
            .is_none_or(|(_, best_count)| count > *best_count)
        {
            best = Some((label, count));
        }
    }
    Ok(best.map(|(label, _)| label))
}
