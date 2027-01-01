//! `features2sites`: TMT site-level log2 ratios.
//!
//! QPX features are joined to localized modification sites on `feature_id`.
//! Each site takes the place of a protein in the ratio method of
//! `features2proteins`, and each precursor (peptidoform and charge) of the
//! site the place of a peptide: a precursor's log2 ratio is its channel over
//! its plex reference, optionally centred on the sample median, and a site's
//! ratio in a sample is the median of its precursors' ratios. A feature with
//! several sites counts for each of them. Sites of one residue are kept apart
//! by multiplicity (the number of sites of the modification on the peptide).

use mokume_io::{
    LocalizationCounts, LocalizedSite, ModificationTargets, PendingOutput, SITE_COLUMNS, SiteRow,
    read_localized_sites, write_site_parquet,
};

use crate::accessions::register_id;
use crate::aggregation::{AggregationMeasurement, RatioAggregation};
use crate::qpx_stream::stream_selected_qpx_features;
use crate::state::CellKey;
use crate::technical_replicates::ReplicatedSamples;
use crate::{
    HashMap, HashSet, IrsConfig, MemoryPlan, Path, PathBuf, PeptideId, ProteinId, QpxFeatureRecord,
    RatioConfig, Result, RunId, SampleId, SdrfLookupCache, SdrfRawTable, SdrfTable,
    StringIdRegistry, WriterBuilder, csv_error, format_float, info, invalid_input,
};

/// Default `--max-local-flr`.
pub const DEFAULT_MAX_LOCAL_FLR: f64 = 0.01;

/// Default `--min-site-probability`: class I sites (localization probability of at
/// least 0.75).
pub const DEFAULT_MIN_SITE_PROBABILITY: f64 = 0.75;

/// Inputs and options of one site quantification. One call quantifies the
/// localization files of one enrichment (for example the phospho runs).
#[derive(Debug, Clone)]
pub struct FeatureToSitesConfig {
    /// QPX feature parquet with `feature_id` and reporter intensities; also the
    /// anchor protein and `psm_ids` of PSMs that carry neither protein nor feature.
    pub parquet: PathBuf,
    /// QPX PSM parquets with `modification_candidates`, one per run.
    pub localization: Vec<PathBuf>,
    pub sdrf: PathBuf,
    /// Protein sequences, to place peptide sites on protein positions.
    pub fasta: PathBuf,
    /// Modification accessions to quantify, e.g. `UNIMOD:21`.
    pub modifications: Vec<String>,
    /// Largest local false localization rate of a kept PSM.
    pub max_local_flr: f64,
    /// Smallest localization probability of each placed site of a modification without
    /// LucXor scores.
    pub min_site_probability: f64,
    /// Fraction merge and per-sample centring of the ratio method.
    pub ratio: RatioConfig,
    /// Reference samples and plexes, as for the ratio method.
    pub irs: IrsConfig,
    /// Long table; parquet when the name ends in `.parquet`, TSV otherwise.
    pub output: PathBuf,
}

/// What happened to the features and localizations.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SitesSummary {
    /// Target feature rows read from the parquet.
    pub features: usize,
    /// Feature rows with at least one localized site.
    pub joined: usize,
    /// Feature rows without a localized site.
    pub unjoined: usize,
    /// Localized features whose `feature_id` is not in the parquet.
    pub unjoined_localized: usize,
    /// Sites (with multiplicity) that have a ratio in at least one sample.
    pub sites: usize,
    pub localization: LocalizationCounts,
}

pub fn run_features_to_sites(config: &FeatureToSitesConfig) -> Result<SitesSummary> {
    if config.localization.is_empty() {
        return Err(invalid_input(
            "features2sites requires at least one localization file",
        ));
    }
    crate::output_paths::check_site_paths(config)?;
    let raw_sdrf = SdrfRawTable::from_path(&config.sdrf)?;
    let (sites, localization) = SiteIndex::read(config, &raw_sdrf)?;
    let sdrf = SdrfTable::from_path(&config.sdrf)?;
    sdrf.warn_shared_source_names();
    // Every site with a ratio is reported, however few precursors it has.
    let ratio = RatioAggregation::from_options(&config.irs, &config.ratio, 0, &sdrf, &raw_sdrf)?;
    let mut join = SiteJoin::new(&sites, &sdrf, ratio);
    let memory = MemoryPlan::unlimited();
    stream_selected_qpx_features(
        &config.parquet,
        Some(&sdrf),
        &memory,
        None,
        false,
        |feature| join.push(&feature),
    )?;
    if join.features > 0 && join.with_feature_id == 0 {
        return Err(invalid_input(format!(
            "QPX parquet `{}` has no feature_id readable as an integer; features2sites joins features to localizations on it",
            config.parquet.display()
        )));
    }
    let unjoined_localized = sites
        .by_feature
        .keys()
        .filter(|id| !join.joined_ids.contains(id))
        .count();
    let (features, joined) = (join.features, join.joined);
    let rows = join.finish()?;
    write_sites(&config.output, &rows)?;
    let summary = SitesSummary {
        features,
        joined,
        unjoined: features - joined,
        unjoined_localized,
        sites: rows
            .iter()
            .map(|row| row.site_id.as_str())
            .collect::<HashSet<_>>()
            .len(),
        localization,
    };
    log_summary(config, &summary, rows.len());
    Ok(summary)
}

/// The localized sites, with an id per site and multiplicity.
struct SiteIndex {
    ids: StringIdRegistry<ProteinId>,
    /// The site of each id, at index `id`.
    sites: Vec<LocalizedSite>,
    /// The site ids of each localized feature, without repeats.
    by_feature: HashMap<i64, Vec<ProteinId>>,
}

impl SiteIndex {
    /// The sites of the localization files; the feature parquet gives the anchor
    /// protein and feature of PSMs without their own, the SDRF where a modification
    /// without candidates can sit.
    fn read(
        config: &FeatureToSitesConfig,
        sdrf: &SdrfRawTable,
    ) -> Result<(Self, LocalizationCounts)> {
        let targets = ModificationTargets::from_sdrf(sdrf, &config.modifications);
        let (localized, counts) = read_localized_sites(
            &config.localization,
            &config.fasta,
            &config.parquet,
            &config.modifications,
            &targets,
            config.max_local_flr,
            config.min_site_probability,
        )?;
        Ok((Self::new(localized)?, counts))
    }

    fn new(localized: Vec<LocalizedSite>) -> Result<Self> {
        let mut index = Self {
            ids: StringIdRegistry::new(),
            sites: Vec::new(),
            by_feature: HashMap::new(),
        };
        for site in localized {
            let id = register_id(&mut index.ids, &site_id(&site), "site")?;
            let feature_sites = index.by_feature.entry(site.feature_id).or_default();
            if !feature_sites.contains(&id) {
                feature_sites.push(id);
            }
            if index.ids.len() > index.sites.len() {
                index.sites.push(site);
            }
        }
        Ok(index)
    }

    fn site(&self, id: ProteinId) -> Option<&LocalizedSite> {
        usize::try_from(u32::from(id))
            .ok()
            .and_then(|index| self.sites.get(index))
    }
}

/// `<protein>_<residue><position>_<modification>_<multiplicity>`.
fn site_id(site: &LocalizedSite) -> String {
    format!(
        "{}_{}{}_{}_{}",
        site.protein, site.residue, site.position, site.modification, site.multiplicity
    )
}

/// Feeds the channel intensities of joined features to the ratio method.
struct SiteJoin<'a> {
    sites: &'a SiteIndex,
    lookup: SdrfLookupCache<'a>,
    replicates: ReplicatedSamples,
    samples: StringIdRegistry<SampleId>,
    precursors: StringIdRegistry<PeptideId>,
    ratio: RatioAggregation,
    features: usize,
    joined: usize,
    with_feature_id: usize,
    joined_ids: HashSet<i64>,
}

impl<'a> SiteJoin<'a> {
    fn new(sites: &'a SiteIndex, sdrf: &'a SdrfTable, ratio: RatioAggregation) -> Self {
        Self {
            sites,
            lookup: SdrfLookupCache::new(sdrf),
            replicates: ReplicatedSamples::new(Some(sdrf)),
            samples: StringIdRegistry::new(),
            precursors: StringIdRegistry::new(),
            ratio,
            features: 0,
            joined: 0,
            with_feature_id: 0,
            joined_ids: HashSet::new(),
        }
    }

    /// One channel of a feature row.
    fn push(&mut self, feature: &QpxFeatureRecord) -> Result<()> {
        if feature.is_decoy == Some(true) {
            return Ok(());
        }
        let index = self.sites;
        let site_ids = feature
            .feature_id
            .and_then(|id| index.by_feature.get(&id).map(|sites| (id, sites)));
        if feature.row_start {
            self.features += 1;
            self.with_feature_id += usize::from(feature.feature_id.is_some());
            if let Some((id, _)) = site_ids {
                self.joined += 1;
                self.joined_ids.insert(id);
            }
        }
        let Some((_, site_ids)) = site_ids else {
            return Ok(());
        };
        let record = self
            .lookup
            .lookup(&feature.run_file_name, feature.label.as_deref())?;
        let sample_name = record.sample_accession.as_str();
        let replicate = self
            .replicates
            .replicate(sample_name, record.technical_replicate);
        let sample = register_id(&mut self.samples, sample_name, "sample")?;
        let precursor = format!("{}/{}", feature.peptidoform, feature.charge);
        let precursor = register_id(&mut self.precursors, &precursor, "precursor")?;
        for &site in site_ids {
            self.ratio.push(AggregationMeasurement {
                protein: site,
                sample,
                peptide: precursor,
                canonical: precursor,
                species: precursor,
                intensity: feature.intensity,
                ion_name: "",
                sample_name,
                data_file: &record.data_file,
                label: record.label.as_deref(),
                transferred: feature.transferred,
                replicate,
                row: 0,
                run: RunId(0),
                measures: feature.measures,
            });
        }
        Ok(())
    }

    /// One row per site and sample with a ratio, ordered by protein, position,
    /// modification, multiplicity and sample.
    fn finish(self) -> Result<Vec<SiteRow>> {
        let Self {
            sites,
            samples,
            mut ratio,
            ..
        } = self;
        let counts = ratio.peptide_counts();
        let mut rows = ratio
            .finalize()?
            .into_iter()
            .map(|(cell, log2_ratio)| {
                site_row(
                    sites,
                    &samples,
                    cell,
                    log2_ratio,
                    counts.get(&cell).copied(),
                )
            })
            .collect::<Result<Vec<_>>>()?;
        rows.sort_by(|a, b| {
            (
                &a.protein,
                a.position,
                &a.modification,
                a.multiplicity,
                &a.sample,
            )
                .cmp(&(
                    &b.protein,
                    b.position,
                    &b.modification,
                    b.multiplicity,
                    &b.sample,
                ))
        });
        Ok(rows)
    }
}

fn site_row(
    sites: &SiteIndex,
    samples: &StringIdRegistry<SampleId>,
    cell: CellKey,
    log2_ratio: f64,
    n_features: Option<usize>,
) -> Result<SiteRow> {
    let site = sites
        .site(cell.protein)
        .ok_or_else(|| invalid_input("site id registry is inconsistent"))?;
    let sample = samples
        .resolve(cell.sample)
        .ok_or_else(|| invalid_input("sample id registry is inconsistent"))?;
    Ok(SiteRow {
        site_id: site_id(site),
        protein: site.protein.clone(),
        residue: site.residue,
        position: site.position,
        modification: site.modification.clone(),
        multiplicity: site.multiplicity,
        sample: sample.to_owned(),
        log2_ratio,
        n_features: n_features.unwrap_or(0),
    })
}

fn write_sites(path: &Path, rows: &[SiteRow]) -> Result<()> {
    let parquet = path
        .extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("parquet"));
    if parquet {
        return write_site_parquet(path, rows);
    }
    let pending = PendingOutput::new(path)?;
    let mut writer = WriterBuilder::new()
        .delimiter(b'\t')
        .from_path(pending.path())
        .map_err(|source| csv_error(path, source))?;
    writer
        .write_record(SITE_COLUMNS)
        .map_err(|source| csv_error(path, source))?;
    for row in rows {
        writer
            .write_record([
                row.site_id.clone(),
                row.protein.clone(),
                row.residue.to_string(),
                row.position.to_string(),
                row.modification.clone(),
                row.multiplicity.to_string(),
                row.sample.clone(),
                format_float(row.log2_ratio),
                row.n_features.to_string(),
            ])
            .map_err(|source| csv_error(path, source))?;
    }
    writer.flush().map_err(|source| crate::MokumeError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    drop(writer);
    pending.commit()
}

fn log_summary(config: &FeatureToSitesConfig, summary: &SitesSummary, rows: usize) {
    let counts = summary.localization;
    info!(
        features = summary.features,
        joined = summary.joined,
        unjoined = summary.unjoined,
        unjoined_localized = summary.unjoined_localized,
        sites = summary.sites,
        rows,
        psms = counts.psms,
        decoys = counts.decoys,
        not_localized = counts.not_localized,
        unknown_run = counts.unknown_run,
        protein_missing = counts.protein_missing,
        no_anchor = counts.no_anchor,
        repeated_peptide = counts.repeated_peptide,
        no_feature = counts.no_feature,
        conflicting_features = counts.conflicting_features,
        output = %config.output.display(),
        "features2sites finished"
    );
}
