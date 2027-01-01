use std::path::Path;

use clap::Parser;
use mokume_core::{SharedPeptides, TransferredFeatures};

use crate::{Cli, Commands, Features2ProteinsArgs, QuantifyCommands};

#[test]
fn stabilization_is_an_opt_in_maxlfq_feature_option() -> mokume_core::Result<()> {
    let argv = [
        "mokume",
        "quantify",
        "features2proteins",
        "-p",
        "features.parquet",
        "-o",
        "proteins.csv",
    ];
    let config = features_to_proteins_args(Cli::parse_from(argv)).into_config()?;
    assert!(!config.maxlfq.stabilize);
    let config =
        features_to_proteins_args(Cli::parse_from(argv.into_iter().chain(["--stabilize"])))
            .into_config()?;
    assert!(config.maxlfq.stabilize);
    for method in ["directlfq", "sum", "pibaq", "top3"] {
        let cli =
            Cli::parse_from(
                argv.into_iter()
                    .chain(["--quant-method", method, "--stabilize"]),
            );
        let Err(error) = features_to_proteins_args(cli).into_config() else {
            panic!("non-MaxLFQ method accepted --stabilize");
        };
        assert!(
            error
                .to_string()
                .contains("--stabilize requires --quant-method maxlfq"),
            "{error}"
        );
    }
    Ok(())
}

#[test]
fn maxlfq_top_n_sum_and_median_default_to_hierarchical() -> mokume_core::Result<()> {
    let argv = [
        "mokume",
        "quantify",
        "features2proteins",
        "-p",
        "features.parquet",
        "-o",
        "proteins.csv",
        "--quant-method",
    ];
    let sample_method = |extra: &[&str]| -> mokume_core::Result<String> {
        let cli = Cli::parse_from(argv.into_iter().chain(extra.iter().copied()));
        Ok(features_to_proteins_args(cli)
            .into_config()?
            .normalization
            .sample_method)
    };
    for method in ["maxlfq", "top3", "sum", "median"] {
        assert_eq!(sample_method(&[method])?, "hierarchical", "{method}");
        assert_eq!(
            sample_method(&[method, "--normalization-proteins", "np.txt"])?,
            "globalmedian",
            "{method}"
        );
    }
    assert_eq!(sample_method(&["intensity"])?, "globalmedian");
    Ok(())
}

#[test]
fn vref_median_centres_its_proteins_unless_told_how_to_normalize() -> mokume_core::Result<()> {
    let argv = [
        "mokume",
        "quantify",
        "features2proteins",
        "-p",
        "features.parquet",
        "-o",
        "proteins.csv",
        "--quant-method",
    ];
    for (options, sample_method, centred) in [
        (&["vref-median"][..], "none", true),
        (
            &["vref-median", "--sample-normalization", "none"],
            "none",
            false,
        ),
        (
            &["vref-median", "--sample-normalization", "global-median"],
            "globalmedian",
            false,
        ),
        (
            &["vref-median", "--normalization-proteins", "np.txt"],
            "globalmedian",
            false,
        ),
        (&["intensity"], "globalmedian", false),
    ] {
        let cli = Cli::parse_from(argv.into_iter().chain(options.iter().copied()));
        let config = features_to_proteins_args(cli).into_config()?.normalization;
        assert_eq!(config.sample_method, sample_method, "{options:?}");
        assert_eq!(config.protein_median_center, centred, "{options:?}");
    }
    Ok(())
}

#[test]
fn directlfq_sample_normalization_stays_on_unless_skipped() -> mokume_core::Result<()> {
    let argv = [
        "mokume",
        "quantify",
        "features2proteins",
        "-p",
        "features.parquet",
        "-o",
        "proteins.csv",
        "--quant-method",
    ];
    let config = features_to_proteins_args(Cli::parse_from(argv.into_iter().chain(["directlfq"])))
        .into_config()?;
    assert!(config.directlfq.normalize_samples);
    let skip = ["directlfq", "--directlfq-no-sample-normalization"];
    let config =
        features_to_proteins_args(Cli::parse_from(argv.into_iter().chain(skip))).into_config()?;
    assert!(!config.directlfq.normalize_samples);
    let cli = Cli::parse_from(
        argv.into_iter()
            .chain(["maxlfq", "--directlfq-no-sample-normalization"]),
    );
    let Err(error) = features_to_proteins_args(cli).into_config() else {
        panic!("MaxLFQ accepted --directlfq-no-sample-normalization");
    };
    assert!(
        error.to_string().contains("only applies to DirectLFQ"),
        "{error}"
    );
    Ok(())
}

#[test]
fn parses_true_spectral_count_psm_input() {
    let cli = Cli::parse_from([
        "mokume",
        "quantify",
        "features2proteins",
        "--psm",
        "input.psm.parquet",
        "--parquet",
        "input.feature.parquet",
        "--sdrf",
        "input.sdrf.tsv",
        "--output",
        "counts.csv",
        "--quant-method",
        "spectral-count",
    ]);
    let args = features_to_proteins_args(cli);
    let Ok(config) = args.into_config() else {
        panic!("expected a valid spectral-count config");
    };
    assert_eq!(
        config.input.psm.as_deref(),
        Some(Path::new("input.psm.parquet"))
    );
    assert_eq!(
        config.input.parquet.as_deref(),
        Some(Path::new("input.feature.parquet"))
    );
    assert_eq!(
        config.quantification,
        mokume_core::QuantMethod::SpectralCount
    );
    assert_eq!(config.normalization.run_method, "none");
    assert_eq!(config.normalization.sample_method, "none");
}

#[test]
fn spectral_count_requires_paired_qpx_inputs() {
    let Err(error) = Cli::try_parse_from([
        "mokume",
        "quantify",
        "features2proteins",
        "--psm",
        "input.psm.parquet",
        "--sdrf",
        "input.sdrf.tsv",
        "--output",
        "counts.csv",
        "--quant-method",
        "spectral-count",
    ]) else {
        panic!("spectral-count accepted a PSM without its feature QPX");
    };
    assert!(error.to_string().contains("--parquet"), "{error}");

    let cli = Cli::parse_from([
        "mokume",
        "quantify",
        "features2proteins",
        "--parquet",
        "input.feature.parquet",
        "--sdrf",
        "input.sdrf.tsv",
        "--output",
        "counts.csv",
        "--quant-method",
        "spectral-count",
    ]);
    let Err(error) = features_to_proteins_args(cli).into_config() else {
        panic!("spectral-count accepted a feature QPX without its PSM QPX");
    };
    assert!(error.to_string().contains("--psm and --parquet"), "{error}");
}

#[test]
fn feature_input_uses_explicit_peptide_count_name() {
    let cli = Cli::parse_from([
        "mokume",
        "quantify",
        "features2proteins",
        "--parquet",
        "input.feature.parquet",
        "--output",
        "counts.csv",
        "--quant-method",
        "peptide-count",
    ]);
    let args = features_to_proteins_args(cli);
    let Ok(config) = args.into_config() else {
        panic!("expected a valid peptide-count config");
    };
    assert_eq!(
        config.quantification,
        mokume_core::QuantMethod::PeptideCount
    );
    assert_eq!(config.normalization.run_method, "none");
    assert_eq!(config.normalization.sample_method, "none");
}

#[test]
fn count_methods_reject_irs() {
    for (method, inputs) in [
        ("peptide-count", vec!["--parquet", "input.feature.parquet"]),
        (
            "spectral-count",
            vec![
                "--psm",
                "input.psm.parquet",
                "--parquet",
                "input.feature.parquet",
            ],
        ),
    ] {
        let mut argv = vec!["mokume", "quantify", "features2proteins"];
        argv.extend(inputs);
        argv.extend([
            "--sdrf",
            "input.sdrf.tsv",
            "--output",
            "counts.csv",
            "--quant-method",
            method,
            "--irs",
            "--irs-reference-sample",
            "Pool",
        ]);
        let cli = Cli::parse_from(argv);
        let args = features_to_proteins_args(cli);
        let Err(error) = args.into_config() else {
            panic!("IRS was accepted for a count method");
        };
        assert!(error.to_string().contains("cannot apply IRS"), "{error}");
    }
}

#[test]
fn pibaq_uses_thirty_aa_and_method_specific_min_unique() {
    let cli = Cli::parse_from([
        "mokume",
        "quantify",
        "features2proteins",
        "--parquet",
        "input.parquet",
        "--output",
        "protein.csv",
        "--quant-method",
        "pibaq",
        "--fasta",
        "proteins.fasta",
    ]);
    let args = features_to_proteins_args(cli);
    let Ok(config) = args.into_config() else {
        panic!("expected a valid piBAQ config");
    };
    assert_eq!(config.pibaq.max_aa, 30);
    assert_eq!(config.filtering.min_unique_peptides, 0);

    let explicit = Cli::parse_from([
        "mokume",
        "quantify",
        "features2proteins",
        "--parquet",
        "input.parquet",
        "--output",
        "protein.csv",
        "--quant-method",
        "pibaq",
        "--fasta",
        "proteins.fasta",
        "--min-unique",
        "0",
    ]);
    let args = features_to_proteins_args(explicit);
    assert!(args.into_config().is_err());
}

#[test]
fn filter_protein_fdr_is_off_by_default_and_parsed_when_given() {
    let base = [
        "mokume",
        "quantify",
        "features2proteins",
        "--parquet",
        "input.parquet",
        "--output",
        "protein.csv",
    ];
    let Ok(config) = features_to_proteins_args(Cli::parse_from(base)).into_config() else {
        panic!("expected a valid features2proteins config");
    };
    assert_eq!(config.protein_fdr_threshold, None);

    let cli = Cli::parse_from(base.iter().copied().chain(["--filter-protein-fdr", "0.01"]));
    let Ok(config) = features_to_proteins_args(cli).into_config() else {
        panic!("expected a valid protein FDR config");
    };
    assert_eq!(config.protein_fdr_threshold, Some(0.01));
}

#[test]
fn min_unique_is_an_opt_in_filter_with_default_zero() {
    let base = [
        "mokume",
        "quantify",
        "features2proteins",
        "--parquet",
        "input.parquet",
        "--output",
        "protein.csv",
    ];
    for method in ["maxlfq", "directlfq", "sum", "median", "top3"] {
        let cli = Cli::parse_from(base.iter().copied().chain(["--quant-method", method]));
        let Ok(config) = features_to_proteins_args(cli).into_config() else {
            panic!("expected a valid {method} config");
        };
        assert_eq!(config.filtering.min_unique_peptides, 0, "{method}");
    }
    let cli = Cli::parse_from(base.iter().copied().chain(["--min-unique", "2"]));
    let Ok(config) = features_to_proteins_args(cli).into_config() else {
        panic!("expected a valid --min-unique 2 config");
    };
    assert_eq!(config.filtering.min_unique_peptides, 2);
}

#[test]
fn transferred_features_are_kept_unless_dropped() {
    let base = [
        "mokume",
        "quantify",
        "features2proteins",
        "--parquet",
        "input.parquet",
        "--output",
        "protein.csv",
    ];
    for (extra, expected) in [
        (&[][..], TransferredFeatures::Keep),
        (
            &["--transferred-features", "keep"][..],
            TransferredFeatures::Keep,
        ),
        (
            &["--transferred-features", "DROP"][..],
            TransferredFeatures::Drop,
        ),
    ] {
        let cli = Cli::parse_from(base.iter().chain(extra).copied());
        let Ok(config) = features_to_proteins_args(cli).into_config() else {
            panic!("expected a valid config for {extra:?}");
        };
        assert_eq!(config.input.transferred_features, expected, "{extra:?}");
    }
}

#[test]
fn shared_peptides_are_dropped_unless_razor() {
    let base = [
        "mokume",
        "quantify",
        "features2proteins",
        "--parquet",
        "input.parquet",
        "--output",
        "protein.csv",
    ];
    for (extra, expected) in [
        (&[][..], SharedPeptides::Drop),
        (&["--shared-peptides", "drop"][..], SharedPeptides::Drop),
        (&["--shared-peptides", "RAZOR"][..], SharedPeptides::Razor),
    ] {
        let cli = Cli::parse_from(base.iter().chain(extra).copied());
        let Ok(config) = features_to_proteins_args(cli).into_config() else {
            panic!("expected a valid config for {extra:?}");
        };
        assert_eq!(config.shared_peptides, expected, "{extra:?}");
    }
}

#[test]
fn explicit_keep_is_valid_for_msstats_input() {
    let cli = Cli::parse_from([
        "mokume",
        "quantify",
        "features2proteins",
        "--msstats",
        "in.csv",
        "--sdrf",
        "s.tsv",
        "--output",
        "out.csv",
        "--transferred-features",
        "keep",
    ]);
    let Ok(config) = features_to_proteins_args(cli).into_config() else {
        panic!("keep should be a no-op for MSstats");
    };
    assert_eq!(config.input.transferred_features, TransferredFeatures::Keep);
}

#[test]
fn filter_protein_fdr_rejects_values_outside_unit_interval() {
    for value in ["1.5", "-0.1", "nan"] {
        let result = Cli::try_parse_from([
            "mokume",
            "quantify",
            "features2proteins",
            "--parquet",
            "input.parquet",
            "--output",
            "protein.csv",
            "--filter-protein-fdr",
            value,
        ]);
        assert!(result.is_err(), "`{value}` should be rejected");
    }
}

#[test]
fn de_covariates_are_kept_in_order() -> mokume_core::Result<()> {
    let argv = [
        "mokume",
        "quantify",
        "features2proteins",
        "-p",
        "features.parquet",
        "-o",
        "proteins.csv",
        "-s",
        "samples.sdrf.tsv",
        "--de-contrast",
        "A",
        "B",
        "--de-output",
        "de.csv",
        "--de-covariate",
        "characteristics[individual]",
        "--de-covariate",
        "batch",
    ];
    let config = features_to_proteins_args(Cli::parse_from(argv)).into_config()?;
    assert_eq!(
        config.differential_expression.covariates,
        ["characteristics[individual]", "batch"]
    );
    assert_eq!(config.differential_expression.method, "auto");
    assert_eq!(config.differential_expression.block, None);
    Ok(())
}

#[test]
fn de_block_enables_differential_expression() -> mokume_core::Result<()> {
    let argv = [
        "mokume",
        "quantify",
        "features2proteins",
        "-p",
        "features.parquet",
        "-o",
        "proteins.csv",
        "-s",
        "samples.sdrf.tsv",
        "--de-contrast",
        "A",
        "B",
        "--de-output",
        "de.csv",
        "--de-block",
        "characteristics[individual]",
    ];
    let config = features_to_proteins_args(Cli::parse_from(argv)).into_config()?;
    assert!(config.differential_expression.enabled);
    assert_eq!(
        config.differential_expression.block.as_deref(),
        Some("characteristics[individual]")
    );
    Ok(())
}

#[test]
fn de_precision_weights_require_lfq_deqms_two_group() -> mokume_core::Result<()> {
    let base = "mokume quantify features2proteins -p features.parquet -o proteins.csv \
                -s samples.sdrf.tsv --de-contrast A B --de-output de.csv --de-precision-weights";
    let parse = |extra: &str| {
        let argv = base.split_whitespace().chain(extra.split_whitespace());
        features_to_proteins_args(Cli::parse_from(argv)).into_config()
    };
    let config = parse("--quant-method directlfq")?;
    assert!(config.differential_expression.enabled);
    assert!(config.differential_expression.precision_weights);
    for (extra, expected) in [
        (
            "--quant-method sum --de-method deqms",
            "requires --quant-method maxlfq or directlfq",
        ),
        ("--quant-method maxlfq", "requires --de-method deqms"),
        (
            "--quant-method directlfq --de-block batch",
            "does not apply to --de-covariate or --de-block",
        ),
    ] {
        let Err(error) = parse(extra) else {
            panic!("{extra} was accepted");
        };
        assert!(error.to_string().contains(expected), "{extra}: {error}");
    }
    Ok(())
}

#[test]
fn export_precision_requires_maxlfq_or_directlfq() -> mokume_core::Result<()> {
    let parse = |method: &str| {
        let argv = format!(
            "mokume quantify features2proteins -p features.parquet -o proteins.csv \
             --quant-method {method} --export-precision precision.csv"
        );
        features_to_proteins_args(Cli::parse_from(argv.split_whitespace())).into_config()
    };
    let config = parse("maxlfq")?;
    assert_eq!(
        config.output.export_precision.as_deref(),
        Some(std::path::Path::new("precision.csv"))
    );
    let Err(error) = parse("top3") else {
        panic!("--export-precision was accepted for top3");
    };
    assert!(
        error
            .to_string()
            .contains("requires --quant-method maxlfq or directlfq")
    );
    Ok(())
}

fn features_to_proteins_args(cli: Cli) -> Box<Features2ProteinsArgs> {
    let Commands::Quantify(quantify) = cli.command else {
        panic!("expected quantify command");
    };
    let QuantifyCommands::Features2Proteins(args) = quantify.command else {
        panic!("expected features2proteins command");
    };
    args
}
