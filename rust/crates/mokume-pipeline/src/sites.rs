//! `features2sites`: TMT site-level log2 ratios.

use mokume_io::LocalizationCounts;

use crate::{IrsConfig, MokumeError, PathBuf, RatioConfig, Result};

/// Inputs and options of one site quantification.
#[derive(Debug, Clone)]
pub struct FeatureToSitesConfig {
    pub parquet: PathBuf,
    pub localization: Vec<PathBuf>,
    pub sdrf: PathBuf,
    pub fasta: PathBuf,
    pub modifications: Vec<String>,
    pub max_local_flr: f64,
    pub ratio: RatioConfig,
    pub irs: IrsConfig,
    pub output: PathBuf,
}

/// What happened to the features and localizations of one run.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SitesSummary {
    pub features: usize,
    pub joined: usize,
    pub unjoined: usize,
    pub unjoined_localized: usize,
    pub sites: usize,
    pub localization: LocalizationCounts,
}

pub fn run_features_to_sites(_config: &FeatureToSitesConfig) -> Result<SitesSummary> {
    Err(MokumeError::NotImplemented {
        stage: "features2sites",
    })
}
