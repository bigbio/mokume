use std::collections::HashSet;
use std::path::{Path, PathBuf};

use clap::Args;
use mokume_core::MokumeError;
use mokume_pipeline::{
    DEFAULT_MAX_LOCAL_FLR, DEFAULT_MIN_SITE_PROBABILITY, FeatureToSitesConfig, SitesSummary,
    run_features_to_sites,
};

use crate::features_to_proteins::RatioArgs;
use crate::parsers::parse_fraction;

/// Extension of the PSM files taken from a `--localization` directory.
const PSM_SUFFIX: &str = ".psm.parquet";

/// Per-sample median centring is the site default: a site's precursors are
/// few, and the sample medians remove the loading differences of the channels.
const DEFAULT_RATIO_NORMALIZATION: &str = "median";

#[derive(Debug, Args)]
pub(crate) struct Features2SitesArgs {
    #[arg(
        short = 'p',
        long = "parquet",
        value_name = "FILE",
        required = true,
        help = "Feature-level QPX input with feature_id, anchor_protein and reporter intensities, and psm_ids for PSM files without feature_id"
    )]
    parquet: PathBuf,

    #[arg(
        long = "localization",
        value_name = "PATH",
        required = true,
        help = "QPX PSM parquet with modification_candidates, or a directory of *.psm.parquet files; repeatable"
    )]
    localization: Vec<PathBuf>,

    #[arg(short = 's', long = "sdrf", value_name = "FILE", required = true)]
    sdrf: PathBuf,

    #[arg(
        long = "fasta",
        value_name = "FILE",
        required = true,
        help = "Protein sequences used to place peptide sites on protein positions"
    )]
    fasta: PathBuf,

    #[arg(
        long = "modification",
        value_name = "ACCESSION",
        required = true,
        help = "UNIMOD accession of a modification to quantify, e.g. UNIMOD:21; repeatable, all present in the localization files"
    )]
    modification: Vec<String>,

    #[arg(
        long = "max-local-flr",
        value_name = "FLR",
        default_value_t = DEFAULT_MAX_LOCAL_FLR,
        value_parser = parse_fraction,
        help = "Largest local false localization rate of a kept PSM (LucXor scores)"
    )]
    max_local_flr: f64,

    #[arg(
        long = "min-site-probability",
        value_name = "PROBABILITY",
        default_value_t = DEFAULT_MIN_SITE_PROBABILITY,
        value_parser = parse_fraction,
        help = "Smallest localization probability of each placed site of a modification without LucXor scores (e.g. onsite --score phosphors, andes IPF)"
    )]
    min_site_probability: f64,

    #[command(flatten)]
    ratio: RatioArgs,

    #[arg(
        short = 'o',
        long = "output",
        value_name = "FILE",
        required = true,
        help = "Long site table; parquet when the name ends in .parquet, TSV otherwise"
    )]
    output: PathBuf,
}

impl Features2SitesArgs {
    /// Check the options that need no file access.
    pub(crate) fn validate_options(&self) -> mokume_core::Result<()> {
        self.ratio.selector_count()?;
        if self.ratio.has_unsupported_missing_reference() {
            return Err(MokumeError::InvalidInput {
                message: "features2sites accepts only --irs-missing-reference drop, which leaves out the samples of a plex without a reference sample".to_owned(),
            });
        }
        Ok(())
    }

    /// The pipeline configuration; directories in `--localization` are
    /// expanded to their `*.psm.parquet` files.
    pub(crate) fn into_config(self) -> mokume_core::Result<FeatureToSitesConfig> {
        self.validate_options()?;
        Ok(FeatureToSitesConfig {
            parquet: self.parquet,
            localization: expand_localization(&self.localization)?,
            sdrf: self.sdrf,
            fasta: self.fasta,
            modifications: self.modification,
            max_local_flr: self.max_local_flr,
            min_site_probability: self.min_site_probability,
            ratio: self.ratio.ratio_config(DEFAULT_RATIO_NORMALIZATION),
            irs: self.ratio.irs_config(false, None, false),
            output: self.output,
        })
    }
}

/// The localization files in the order given, each read once however often it is
/// named (directly, through its directory, or by another spelling of its path).
fn expand_localization(paths: &[PathBuf]) -> mokume_core::Result<Vec<PathBuf>> {
    let mut seen = HashSet::new();
    let mut files = Vec::new();
    for path in paths {
        let expanded = if path.is_dir() {
            psm_files(path)?
        } else {
            vec![path.clone()]
        };
        for file in expanded {
            // A path that cannot be resolved is kept as given; the reader reports it.
            let key = std::fs::canonicalize(&file).unwrap_or_else(|_| file.clone());
            if seen.insert(key) {
                files.push(file);
            }
        }
    }
    Ok(files)
}

fn psm_files(directory: &Path) -> mokume_core::Result<Vec<PathBuf>> {
    let io_error = |source| MokumeError::Io {
        path: directory.to_path_buf(),
        source,
    };
    let mut files = Vec::new();
    for entry in std::fs::read_dir(directory).map_err(io_error)? {
        let path = entry.map_err(io_error)?.path();
        let is_psm = path
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.ends_with(PSM_SUFFIX));
        if is_psm && path.is_file() {
            files.push(path);
        }
    }
    files.sort();
    if files.is_empty() {
        return Err(MokumeError::InvalidInput {
            message: format!(
                "no *{PSM_SUFFIX} files found in localization directory `{}`",
                directory.display()
            ),
        });
    }
    Ok(files)
}

pub(crate) fn dispatch(args: Features2SitesArgs) -> mokume_core::Result<()> {
    let config = args.into_config()?;
    let summary = run_features_to_sites(&config)?;
    print_summary(&summary);
    Ok(())
}

fn print_summary(summary: &SitesSummary) {
    let counts = summary.localization;
    println!("features read: {}", summary.features);
    println!("  with a localized site: {}", summary.joined);
    println!("  without a localized site: {}", summary.unjoined);
    println!(
        "localized features absent from the parquet: {}",
        summary.unjoined_localized
    );
    println!("sites quantified: {}", summary.sites);
    println!("PSMs read: {}", counts.psms);
    println!("  decoys: {}", counts.decoys);
    println!(
        "  not localized (local FLR, site probability or several possible positions): {}",
        counts.not_localized
    );
    println!(
        "    of which in a run that is not an SDRF data file: {}",
        counts.unknown_run
    );
    println!(
        "  protein missing from the FASTA: {}",
        counts.protein_missing
    );
    println!(
        "  peptide repeated in its protein: {}",
        counts.repeated_peptide
    );
    println!(
        "  linked to no feature (feature_id or psm_ids): {}",
        counts.no_feature
    );
    println!(
        "  without an anchor protein (PSM or feature): {}",
        counts.no_anchor
    );
    println!(
        "features localized to different residues by their PSMs: {}",
        counts.conflicting_features
    );
}
