use std::path::PathBuf;

use clap::Args;
use mokume_core::{FilterConfig, PibaqConfig, QuantMethod, TmtInterferenceFloor};

use crate::PibaqDigestRequest;
use crate::parsers::{
    QuantMethodArg, parse_correlation, parse_fraction, parse_memory, parse_nonnegative_f64,
    parse_positive_usize, parse_quant_method, parse_tmt_floor, parse_transferred_weight,
};

mod config;
mod de_args;

use de_args::DeArgs;

#[derive(Debug, Args)]
pub(crate) struct Features2ProteinsArgs {
    #[arg(
        short = 'p',
        long = "parquet",
        value_name = "FILE",
        required_unless_present_any = ["msstats", "psm"],
        conflicts_with = "msstats",
        help = "Feature-level QPX input for protein quantification; also supplies protein-group assignments for spectral-count"
    )]
    parquet: Option<PathBuf>,

    #[arg(
        long = "msstats",
        value_name = "FILE",
        required_unless_present_any = ["parquet", "psm"],
        conflicts_with_all = ["parquet", "psm"],
        requires = "sdrf",
        help = "Feature-level MSstats input for protein quantification; requires SDRF metadata"
    )]
    msstats: Option<PathBuf>,

    #[arg(
        long = "psm",
        value_name = "FILE",
        required_unless_present_any = ["parquet", "msstats"],
        conflicts_with = "msstats",
        requires_all = ["sdrf", "parquet"],
        help = "PSM-level QPX input for spectral-count; requires matching feature QPX via --parquet"
    )]
    psm: Option<PathBuf>,

    #[arg(short = 'o', long = "output", value_name = "FILE")]
    output: PathBuf,

    #[arg(short = 's', long = "sdrf", value_name = "FILE")]
    sdrf: Option<PathBuf>,

    #[arg(long = "run", value_name = "FILE", conflicts_with = "sdrf")]
    run: Option<PathBuf>,

    #[arg(
        long = "quant-method",
        default_value = "maxlfq",
        value_name = "METHOD",
        value_parser = parse_quant_method,
        help = "[possible values: directlfq, pibaq, maxlfq, sum, median, ratio, vref-median, \
abd, intensity, peptide-count, spectral-count, top<N> (e.g. top3)]"
    )]
    quant_method: QuantMethodArg,

    #[arg(long = "min-aa", value_name = "N", default_value_t = FilterConfig::default().min_aa)]
    min_aa: usize,

    #[arg(
        long = "min-unique",
        value_name = "N",
        help = "Opt-in filter: keep a protein/sample cell only with at least N distinct \
peptides (default: 0, no filtering; 1 keeps the same cells as 0)"
    )]
    min_unique: Option<usize>,

    #[arg(
        long = "filter-protein-fdr",
        value_name = "FRACTION",
        value_parser = parse_fraction,
        help = "Keep protein groups whose best QPX pg_global_qvalue is <= FRACTION (e.g. 0.01)"
    )]
    filter_protein_fdr: Option<f64>,

    #[arg(
        long = "transferred-features",
        value_name = "MODE",
        value_parser = ["keep", "drop"],
        ignore_case = true,
        help = "QPX features without an identification in their run (match between runs): keep or drop [default: keep]"
    )]
    transferred_features: Option<String>,

    #[arg(
        long = "transferred-weight",
        value_name = "WEIGHT",
        value_parser = parse_transferred_weight,
        help = "MaxLFQ and top<N> only: weight in (0, 1] of QPX features without an identification in their run; MaxLFQ takes weighted pair medians and top<N> takes identified peptides first [default: off]"
    )]
    transferred_weight: Option<f64>,

    #[arg(
        long = "shared-peptides",
        value_name = "MODE",
        value_parser = ["drop", "razor"],
        ignore_case = true,
        help = "Shared feature rows (unique = false, except QPX peptides unique to their protein group): drop them, or count each for the protein group in its own row (razor); not for pibaq or spectral-count; razor requires QPX --parquet input [default: drop]"
    )]
    shared_peptides: Option<String>,

    #[arg(long = "keep-contaminants", help = "Decoys are always removed")]
    keep_contaminants: bool,

    #[arg(long = "run-normalization", value_name = "METHOD", value_parser = [
        "none", "mean", "median", "max", "global", "max-min", "iqr",
    ], ignore_case = true,
    hide_possible_values = true,
    help = "[default: median; directlfq, ratio, peptide-count, spectral-count: none]\n\
[possible values: none, mean, median, max, global, max-min, iqr]"
    )]
    run_normalization: Option<String>,

    #[arg(long = "sample-normalization", value_name = "METHOD", value_parser = [
        "none",
        "global-median",
        "condition-median",
        "hierarchical",
        "quantile",
        "median-center",
        "mean-center",
        "rlr",
        "loess",
        "tmm",
    ], ignore_case = true,
    hide_possible_values = true,
    help = "[default: global-median; maxlfq, top<N>, sum and median without\n\
--normalization-proteins: hierarchical;\n\
directlfq, ratio, peptide-count, spectral-count: none]\n\
[possible values: none, global-median, condition-median, hierarchical, quantile, median-center, \
mean-center, rlr, loess, tmm]"
    )]
    sample_normalization: Option<String>,

    #[arg(
        long = "protein-median-center",
        help = "After aggregation and IRS, scale each sample so its median over proteins \
equals the median of all sample medians; unavailable for count methods"
    )]
    protein_median_center: bool,

    #[arg(
        long = "normalization-proteins",
        value_name = "FILE",
        help = "Unavailable for directlfq, ratio, peptide-count, spectral-count"
    )]
    normalization_proteins: Option<PathBuf>,

    #[arg(short = 'f', long = "fasta", value_name = "FILE")]
    fasta: Option<PathBuf>,

    #[arg(
        long = "pibaq-enzyme",
        value_name = "NAME",
        help = "piBAQ only [default: Trypsin]"
    )]
    pibaq_enzyme: Option<String>,

    #[arg(
        long = "pibaq-max-aa",
        value_name = "N",
        help = "piBAQ only [default: 30]"
    )]
    pibaq_max_aa: Option<usize>,

    #[arg(
        long = "pibaq-missed-cleavages",
        value_name = "N",
        help = "piBAQ only [default: 0]"
    )]
    pibaq_missed_cleavages: Option<usize>,

    #[arg(
        long = "pibaq-min-shared",
        value_name = "N",
        help = "piBAQ only [default: 2]"
    )]
    pibaq_min_shared: Option<usize>,

    #[arg(long = "pibaq-families", value_name = "FILE")]
    pibaq_families_yaml: Option<PathBuf>,

    #[arg(
        long = "pibaq-min-anchors",
        value_name = "N",
        help = "piBAQ only [default: 1]"
    )]
    pibaq_min_anchors: Option<usize>,

    #[arg(
        long = "pibaq-shared",
        value_name = "MODE",
        value_parser = ["unique", "stable-ratio", "proportional"],
        ignore_case = true,
        help = "Shared-peptide handling [default: unique; proportional = legacy piBAQ]"
    )]
    pibaq_shared: Option<String>,

    #[arg(
        long = "pibaq-family-rows",
        value_name = "MODE",
        value_parser = ["family-only", "all", "none"],
        ignore_case = true,
        help = "Family-level rows [default: family-only; none with proportional]"
    )]
    pibaq_family_rows: Option<String>,

    #[arg(
        long = "pibaq-evidence",
        value_name = "FILE",
        help = "Write per-row piBAQ evidence (family, class, peptide counts) as TSV"
    )]
    pibaq_evidence: Option<PathBuf>,

    #[arg(
        long = "directlfq-min-nonan",
        value_name = "N",
        value_parser = parse_positive_usize
    )]
    directlfq_min_nonan: Option<usize>,

    #[arg(long = "maxlfq-min-ratio-count", value_name = "N", value_parser = parse_positive_usize,
        help = "MaxLFQ only: minimum shared peptide species per sample pair [default: 2]")]
    maxlfq_min_ratio_count: Option<usize>,

    #[arg(
        long,
        help = "Enable large-ratio stabilization (MaxLFQ only; default: off)"
    )]
    stabilize: bool,

    #[arg(
        long = "directlfq-num-samples-quadratic",
        value_name = "N",
        value_parser = parse_positive_usize
    )]
    directlfq_num_samples_quadratic: Option<usize>,

    #[arg(
        long = "directlfq-no-sample-normalization",
        help = "DirectLFQ only: skip its global sample normalization"
    )]
    directlfq_no_sample_normalization: bool,

    #[arg(long = "export-peptides", value_name = "FILE")]
    export_peptides: Option<PathBuf>,

    #[arg(long = "export-unnormalized-peptides", value_name = "FILE")]
    export_unnormalized_peptides: Option<PathBuf>,

    #[arg(long = "export-unimputed", value_name = "FILE")]
    export_unimputed: Option<PathBuf>,

    #[arg(long = "export-ions", value_name = "FILE")]
    export_ions: Option<PathBuf>,

    #[arg(long = "export-precision", value_name = "FILE")]
    export_precision: Option<PathBuf>,

    #[arg(long = "batch-correction")]
    batch_correction: bool,

    #[arg(
        long = "batch-method",
        value_name = "METHOD",
        value_parser = ["sample-prefix", "column"],
        ignore_case = true
    )]
    batch_method: Option<String>,

    #[arg(long = "batch-column", value_name = "COLUMN")]
    batch_column: Option<String>,

    #[arg(long = "batch-covariate", value_name = "COLUMN")]
    batch_covariate: Vec<String>,

    #[arg(long = "batch-nonparametric")]
    batch_nonparametric: bool,

    #[arg(long = "batch-mean-only")]
    batch_mean_only: bool,

    #[arg(long = "batch-ref", value_name = "LABEL")]
    batch_ref: Option<String>,

    #[arg(long = "irs", help = "Unavailable for count methods")]
    irs: bool,

    #[arg(long = "irs-reference-sample", value_name = "SAMPLE")]
    irs_reference_sample: Vec<String>,

    #[arg(long = "irs-sdrf-column", value_name = "COLUMN")]
    irs_sdrf_column: Option<String>,

    #[arg(long = "irs-sdrf-value", value_name = "VALUE")]
    irs_sdrf_value: Vec<String>,

    #[arg(long = "irs-reference-regex", value_name = "REGEX")]
    irs_reference_regex: Option<String>,

    #[arg(
        long = "irs-stat",
        value_name = "STAT",
        value_parser = ["median", "mean"],
        ignore_case = true
    )]
    irs_stat: Option<String>,

    #[arg(long = "irs-remove-reference")]
    irs_remove_reference: bool,

    #[arg(
        long = "irs-plex-column",
        value_name = "COLUMN",
        help = "SDRF column naming the plex, of each channel for ratio and of each source name for IRS (default: from the data files)"
    )]
    irs_plex_column: Option<String>,

    #[arg(
        long = "irs-missing-reference",
        value_name = "MODE",
        value_parser = ["keep", "drop", "plex-median"],
        ignore_case = true,
        help = "Proteins without a reference value in a plex: keep unscaled, drop, or use the plex median factor [default: keep]; with ratio, drop leaves out a plex without a reference sample instead of failing"
    )]
    irs_missing_reference: Option<String>,

    #[arg(
        long = "tmt-row-merge",
        value_name = "MODE",
        value_parser = ["max", "best-row"],
        ignore_case = true,
        help = "Repeated rows of one ion in one plex: max per channel, or the row with the highest reporter sum [default: max]"
    )]
    tmt_row_merge: Option<String>,

    #[arg(
        long = "tmt-impurity",
        value_name = "FILE",
        help = "Reporter isotope-impurity table (channel, -2, -1, +1, +2 in percent); rejected when companion QPX provenance declares isotope_corrected=true"
    )]
    tmt_impurity: Option<PathBuf>,

    #[arg(
        long = "tmt-interference-floor",
        value_name = "auto|FRACTION",
        value_parser = parse_tmt_floor,
        help = "Subtract an additive co-isolation floor from reporter channels (fraction of the row mean, or auto per plex)"
    )]
    tmt_interference_floor: Option<TmtInterferenceFloor>,

    #[arg(
        long = "tmt-floor-quantile",
        value_name = "FRACTION",
        value_parser = parse_fraction,
        help = "Ratio quantile for --tmt-interference-floor auto [default: 0.01]"
    )]
    tmt_floor_quantile: Option<f64>,

    #[arg(
        long = "coverage-threshold",
        value_name = "FRACTION",
        value_parser = parse_fraction
    )]
    coverage_threshold: Option<f64>,

    #[arg(
        long = "min-sample-correlation",
        value_name = "CORRELATION",
        value_parser = parse_correlation,
        requires = "sdrf",
        help = "Minimum mean within-condition Pearson correlation"
    )]
    min_sample_correlation: Option<f64>,

    #[arg(
        long = "ratio-fraction-merge",
        value_name = "METHOD",
        value_parser = ["mean", "max"],
        ignore_case = true
    )]
    ratio_fraction_merge: Option<String>,

    #[arg(
        long = "ratio-normalization",
        value_name = "METHOD",
        value_parser = ["none", "median"],
        ignore_case = true,
        help = "Centre the peptide log2 ratios of each sample in each plex before the protein median: none or median (ratio only)"
    )]
    ratio_normalization: Option<String>,

    #[arg(long = "impute-method", value_name = "METHOD", value_parser = [
        "mean",
        "median",
        "zero",
        "most-frequent",
        "knn",
        "minprob",
        "mindet",
        "qrilc",
        "seqknn",
        "impseq",
        "gms",
        "bpca",
        "impseqrob",
    ], ignore_case = true)]
    impute_method: Option<String>,

    #[arg(
        long = "impute-quantile",
        value_name = "FRACTION",
        value_parser = parse_fraction
    )]
    impute_quantile: Option<f64>,

    #[arg(
        long = "impute-n-neighbors",
        value_name = "N",
        value_parser = parse_positive_usize
    )]
    impute_n_neighbors: Option<usize>,

    #[arg(long = "impute-seed", value_name = "N")]
    impute_seed: Option<u64>,

    #[arg(long = "impute-tune-sigma", value_name = "VALUE", value_parser = parse_nonnegative_f64)]
    impute_tune_sigma: Option<f64>,

    #[command(flatten)]
    de: DeArgs,

    #[arg(
        long = "memory",
        value_name = "SIZE",
        value_parser = parse_memory,
        help = "Soft resident-memory budget (e.g. 1GB); also limits QPX buffering"
    )]
    memory: Option<String>,

    #[arg(
        short = 't',
        long = "threads",
        value_name = "N",
        value_parser = parse_positive_usize
    )]
    threads: Option<usize>,
}

impl Features2ProteinsArgs {
    pub(crate) fn into_config(self) -> mokume_core::Result<mokume_core::FeatureToProteinsConfig> {
        config::into_config(self)
    }

    pub(crate) fn into_pibaq_digest_request(self) -> Option<PibaqDigestRequest> {
        if self.quant_method.method != QuantMethod::Pibaq {
            return None;
        }
        let fasta = self.fasta?;
        let defaults = PibaqConfig::default();
        fasta.is_file().then_some(PibaqDigestRequest {
            fasta,
            enzyme: self.pibaq_enzyme.unwrap_or(defaults.enzyme),
            min_aa: self.min_aa,
            max_aa: self.pibaq_max_aa.unwrap_or(defaults.max_aa),
            missed_cleavages: self
                .pibaq_missed_cleavages
                .unwrap_or(defaults.missed_cleavages),
        })
    }
}
