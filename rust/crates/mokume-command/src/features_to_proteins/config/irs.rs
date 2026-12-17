use mokume_core::{IrsConfig, MokumeError, QuantMethod};

use super::{Features2ProteinsArgs, invalid_input};

pub(super) fn resolve_irs(
    args: &Features2ProteinsArgs,
    quantification: QuantMethod,
) -> mokume_core::Result<IrsConfig> {
    let selector_count = args.ratio.selector_count()?;
    validate_irs_mode(args, quantification, selector_count)?;
    Ok(args
        .ratio
        .irs_config(args.irs, args.irs_stat.as_ref(), args.irs_remove_reference))
}

fn validate_irs_mode(
    args: &Features2ProteinsArgs,
    quantification: QuantMethod,
    selector_count: usize,
) -> mokume_core::Result<()> {
    if matches!(
        quantification,
        QuantMethod::PeptideCount | QuantMethod::SpectralCount
    ) && args.irs
    {
        return Err(MokumeError::InvalidInput {
            message: format!("{quantification} quantification cannot apply IRS"),
        });
    }
    if quantification == QuantMethod::Ratio {
        validate_ratio_reference_options(args)?;
    } else if !args.irs
        && (selector_count > 0
            || args.irs_stat.is_some()
            || args.irs_remove_reference
            || args.ratio.irs_plex_column.is_some()
            || args.ratio.irs_missing_reference.is_some())
    {
        return Err(invalid_input("IRS options require --irs"));
    }
    if args.irs && args.sdrf.is_none() {
        return Err(invalid_input("IRS options require --sdrf option"));
    }
    Ok(())
}

/// Ratio takes its reference samples and plexes from the IRS options but runs no
/// IRS; `--irs-missing-reference drop` lets it leave out a plex without reference.
fn validate_ratio_reference_options(args: &Features2ProteinsArgs) -> mokume_core::Result<()> {
    if args.irs {
        return Err(invalid_input("Ratio quantification cannot also apply IRS"));
    }
    if args.irs_stat.is_some() || args.irs_remove_reference {
        return Err(invalid_input(
            "--irs-stat and --irs-remove-reference do not apply to --quant-method ratio",
        ));
    }
    if args.ratio.has_unsupported_missing_reference() {
        return Err(invalid_input(
            "--quant-method ratio accepts only --irs-missing-reference drop, which leaves out the samples of a plex without a reference sample",
        ));
    }
    Ok(())
}
