use clap::Args;
use mokume_core::{IrsConfig, IrsMissingReference, MokumeError, RatioConfig};

/// Reference samples, plexes and centring of the ratio method, shared by
/// `features2proteins` and `features2sites`.
#[derive(Debug, Args)]
pub(crate) struct RatioArgs {
    #[arg(long = "irs-reference-sample", value_name = "SAMPLE")]
    pub(crate) irs_reference_sample: Vec<String>,

    #[arg(long = "irs-sdrf-column", value_name = "COLUMN")]
    pub(crate) irs_sdrf_column: Option<String>,

    #[arg(long = "irs-sdrf-value", value_name = "VALUE")]
    pub(crate) irs_sdrf_value: Vec<String>,

    #[arg(long = "irs-reference-regex", value_name = "REGEX")]
    pub(crate) irs_reference_regex: Option<String>,

    #[arg(
        long = "irs-plex-column",
        value_name = "COLUMN",
        help = "SDRF column naming the plex, of each channel for ratio and features2sites and of each source name for IRS (default: from the data files)"
    )]
    pub(crate) irs_plex_column: Option<String>,

    #[arg(
        long = "irs-missing-reference",
        value_name = "MODE",
        value_parser = ["keep", "drop", "plex-median"],
        ignore_case = true,
        help = "A plex without a reference value. features2proteins IRS: keep (leave it unscaled, the default), drop, or plex-median (scale by the plex median factor). The ratio method (features2proteins --quant-method ratio, and features2sites) accepts only drop, which leaves out the samples of that plex; without it such a plex is an error"
    )]
    pub(crate) irs_missing_reference: Option<String>,

    #[arg(
        long = "ratio-fraction-merge",
        value_name = "METHOD",
        value_parser = ["mean", "max"],
        ignore_case = true
    )]
    pub(crate) ratio_fraction_merge: Option<String>,

    #[arg(
        long = "ratio-normalization",
        value_name = "METHOD",
        value_parser = ["none", "median"],
        ignore_case = true,
        help = "Centre the log2 ratios of each sample in each plex on their median before the protein (site) median: none or median [features2proteins: ratio only, default none; features2sites: default median]"
    )]
    pub(crate) ratio_normalization: Option<String>,
}

impl RatioArgs {
    /// Number of reference selectors given (samples, SDRF column and values, or regex).
    pub(crate) fn selector_count(&self) -> mokume_core::Result<usize> {
        if self.irs_sdrf_column.is_some() == self.irs_sdrf_value.is_empty() {
            return Err(MokumeError::InvalidInput {
                message: "--irs-sdrf-column and --irs-sdrf-value must be provided together"
                    .to_owned(),
            });
        }
        let selector_count = usize::from(!self.irs_reference_sample.is_empty())
            + usize::from(self.irs_sdrf_column.is_some())
            + usize::from(self.irs_reference_regex.is_some());
        if selector_count > 1 {
            return Err(MokumeError::InvalidInput {
                message: "choose one reference selector: samples, SDRF column+values, or regex"
                    .to_owned(),
            });
        }
        Ok(selector_count)
    }

    /// Whether `--irs-missing-reference` names a mode the ratio method lacks;
    /// it takes only `drop`.
    pub(crate) fn has_unsupported_missing_reference(&self) -> bool {
        self.irs_missing_reference
            .as_deref()
            .is_some_and(|mode| !mode.eq_ignore_ascii_case("drop"))
    }

    /// The reference and plex options as an [`IrsConfig`].
    pub(crate) fn irs_config(
        &self,
        enabled: bool,
        stat: Option<&String>,
        remove_reference: bool,
    ) -> IrsConfig {
        let defaults = IrsConfig::default();
        IrsConfig {
            enabled,
            reference_samples: (!self.irs_reference_sample.is_empty())
                .then(|| self.irs_reference_sample.clone()),
            sdrf_column: self.irs_sdrf_column.clone(),
            sdrf_values: (!self.irs_sdrf_value.is_empty()).then(|| self.irs_sdrf_value.clone()),
            reference_regex: self
                .irs_reference_regex
                .clone()
                .unwrap_or(defaults.reference_regex),
            stat: stat.cloned().unwrap_or(defaults.stat),
            remove_reference,
            plex_column: self.irs_plex_column.clone(),
            missing_reference: match self
                .irs_missing_reference
                .as_deref()
                .map(str::to_ascii_lowercase)
                .as_deref()
            {
                Some("drop") => IrsMissingReference::Drop,
                Some("plex-median") => IrsMissingReference::PlexMedian,
                _ => IrsMissingReference::Keep,
            },
        }
    }

    /// The fraction merge and centring as a [`RatioConfig`]; `normalization`
    /// is the command's default when `--ratio-normalization` is not given.
    pub(crate) fn ratio_config(&self, default_normalization: &str) -> RatioConfig {
        let defaults = RatioConfig::default();
        RatioConfig {
            fraction_merge: self
                .ratio_fraction_merge
                .clone()
                .unwrap_or(defaults.fraction_merge),
            normalization: self
                .ratio_normalization
                .as_deref()
                .map_or_else(|| default_normalization.to_owned(), str::to_ascii_lowercase),
        }
    }
}
