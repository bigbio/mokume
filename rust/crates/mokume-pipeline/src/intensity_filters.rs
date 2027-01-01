use crate::accessions::{protein_group_name, run_qc_key, sample_name, sdrf_record};
use crate::normalization_factors::passes_feature_filter;
use crate::qpx_stream::stream_prepass_qpx_features;
use crate::run_qc::RunQcSource;
use crate::state::RunQcKey;
use crate::{
    HashMap, HashSet, IntensityFilterConfig, MemoryPlan, NamedScoreFilterConfig, Path, Result,
    SdrfLookupCache, SdrfTable, filters, quantile_linear,
};

/// The group-level intensity filters that need a per-sample buffering pre-pass
/// (CV and quantile). Quantile bounds use the CV survivors.
#[derive(Debug, Default)]
pub(crate) struct IntensityGroupFilters {
    /// `(sample, ProteinName, PeptideCanonical)` triples dropped by the CV filter.
    pub(crate) cv_dropped: HashSet<(String, String, String)>,
    /// Per-sample `[lower, upper]` QuantileFilter bounds over the post-CV set.
    pub(crate) quantile_bounds: HashMap<String, (f64, f64)>,
}

/// Buffer raw intensities by sample, protein group and canonical peptide
/// after the load-time and `min_unique` gates. Drop groups whose sample CV
/// exceeds `cv_threshold`. Groups with a single measurement or non-positive
/// mean pass. Pool the surviving intensities per sample to compute linearly
/// interpolated quantile bounds in f64.
///
/// The pre-pass runs before per-row peptide filters, so features later
/// excluded by length, charge, modification or missed cleavage can affect
/// these statistics.
pub(crate) fn collect_intensity_group_filters(
    parquet: &Path,
    sdrf: Option<&SdrfTable>,
    source: &RunQcSource<'_>,
    intensity: &IntensityFilterConfig,
    run_qc_excluded: &HashSet<RunQcKey>,
    named_score: Option<&NamedScoreFilterConfig>,
) -> Result<IntensityGroupFilters> {
    let cv_active = intensity.cv_threshold.is_some();
    let quantile_active = intensity.quantile_lower > 0.0 || intensity.quantile_upper < 1.0;
    if !cv_active && !quantile_active {
        return Ok(IntensityGroupFilters::default());
    }
    let (group_intensities, cell_canonicals) = buffer_group_intensities(
        parquet,
        sdrf,
        source,
        intensity,
        run_qc_excluded,
        named_score,
    )?;
    let min_unique = if source.keep_shared_peptides {
        0
    } else {
        source.min_unique_peptides
    };

    Ok(finish_group_intensity_filters(
        group_intensities,
        &cell_canonicals,
        min_unique,
        intensity,
        quantile_active,
    ))
}

type GroupIntensities = HashMap<(String, String, String), Vec<f64>>;
type CellCanonicals = HashMap<(String, String), HashSet<String>>;

fn buffer_group_intensities(
    parquet: &Path,
    sdrf: Option<&SdrfTable>,
    source: &RunQcSource<'_>,
    intensity: &IntensityFilterConfig,
    run_qc_excluded: &HashSet<RunQcKey>,
    named_score: Option<&NamedScoreFilterConfig>,
) -> Result<(GroupIntensities, CellCanonicals)> {
    // MinIntensityFilter runs in the pipeline ahead of both CV and Quantile, so
    // apply the same floor before collecting (a no-op beyond the `> 0` load filter
    // when `min_intensity == 0`).
    let min_floor =
        filters::effective_min_intensity(intensity.min_intensity, intensity.remove_zero_intensity);
    // Phase 1: buffer per `(sample, protein, canonical)` the raw intensities, and
    // per `(sample, protein)` the distinct canonicals (for the `min_unique` gate),
    // applying the same load-time filters as ingest.
    //
    // Include contaminant rows in the pre-pass. Ingest applies the
    // contaminant filter after these group-level decisions.
    let mut group_intensities: GroupIntensities = HashMap::new();
    let mut cell_canonicals: CellCanonicals = HashMap::new();
    let mut sdrf_lookup = sdrf.map(SdrfLookupCache::new);
    let memory = MemoryPlan::unlimited();
    stream_prepass_qpx_features(parquet, sdrf, &memory, named_score, |feature| {
        if !passes_feature_filter(&feature, source.filtering, source.keep_shared_peptides) {
            return Ok(());
        }
        let Some(protein_group) = protein_group_name(&feature.protein_accessions) else {
            return Ok(());
        };
        if feature.intensity < min_floor {
            return Ok(());
        }
        let sdrf_record = sdrf_record(&feature, sdrf_lookup.as_mut())?;
        let sample = sample_name(&feature, sdrf_record);
        let run_key = run_qc_key(&feature, sdrf_record, sample.clone());
        if run_qc_excluded.contains(&run_key) {
            return Ok(());
        }
        cell_canonicals
            .entry((sample.clone(), protein_group.clone()))
            .or_default()
            .insert(feature.sequence.clone());
        group_intensities
            .entry((sample, protein_group, feature.sequence.clone()))
            .or_default()
            .push(feature.intensity);
        Ok(())
    })?;

    Ok((group_intensities, cell_canonicals))
}

fn finish_group_intensity_filters(
    group_intensities: GroupIntensities,
    cell_canonicals: &CellCanonicals,
    min_unique: usize,
    intensity: &IntensityFilterConfig,
    quantile_active: bool,
) -> IntensityGroupFilters {
    // Apply `min_unique` before CV. Pool the surviving intensities by sample
    // for the quantile bounds.
    let mut cv_dropped = HashSet::new();
    let mut per_sample: HashMap<String, Vec<f64>> = HashMap::new();
    for ((sample, protein, canonical), intensities) in group_intensities {
        // The `min_unique` gate keys on `(sample, protein)`: a protein with too
        // few distinct canonicals never reaches the filter pipeline, so its rows
        // feed neither the CV nor the quantile bounds.
        let canonical_count = cell_canonicals
            .get(&(sample.clone(), protein.clone()))
            .map_or(0, HashSet::len);
        if canonical_count < min_unique {
            continue;
        }
        if let Some(threshold) = intensity.cv_threshold {
            // Keep undefined CVs. Round the computed CV to f32 before
            // comparing with the f64 threshold.
            if let Some(cv) = filters::coefficient_of_variation(&intensities)
                && f64::from(cv as f32) > threshold
            {
                cv_dropped.insert((sample, protein, canonical));
                continue;
            }
        }
        if quantile_active {
            per_sample.entry(sample).or_default().extend(intensities);
        }
    }

    let quantile_bounds = group_quantile_bounds(per_sample, intensity, quantile_active);
    IntensityGroupFilters {
        cv_dropped,
        quantile_bounds,
    }
}

fn group_quantile_bounds(
    per_sample: HashMap<String, Vec<f64>>,
    intensity: &IntensityFilterConfig,
    quantile_active: bool,
) -> HashMap<String, (f64, f64)> {
    let mut quantile_bounds = HashMap::new();
    if quantile_active {
        for (sample, mut values) in per_sample {
            values.retain(|value| value.is_finite());
            if values.is_empty() {
                continue;
            }
            let lower = quantile_linear(&mut values, intensity.quantile_lower);
            let upper = quantile_linear(&mut values, intensity.quantile_upper);
            if let (Some(lower), Some(upper)) = (lower, upper) {
                quantile_bounds.insert(sample, (lower, upper));
            }
        }
    }
    quantile_bounds
}
