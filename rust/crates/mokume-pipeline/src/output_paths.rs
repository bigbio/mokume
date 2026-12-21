//! The input and output files of each pipeline command, checked before any
//! input is read, so a typo cannot replace the QPX data or one result with
//! another.

use mokume_io::check_output_paths;

use crate::exports::parquet_sibling;
use crate::sites::FeatureToSitesConfig;
use crate::{FeatureToPeptidesConfig, FeatureToProteinsConfig, PathBuf, Result, SdrfTable, de};

pub(crate) fn check_protein_paths(
    config: &FeatureToProteinsConfig,
    sdrf: Option<&SdrfTable>,
) -> Result<()> {
    let input = &config.input;
    let inputs = [
        input.parquet.as_deref(),
        input.msstats.as_deref(),
        input.psm.as_deref(),
        input.sdrf.as_deref(),
        input.run.as_deref(),
        input.fasta.as_deref(),
        config.normalization.normalization_proteins.as_deref(),
        config.pibaq.families_yaml.as_deref(),
        config.tmt.impurity_table.as_deref(),
        config.differential_expression.contrasts_file.as_deref(),
    ];
    let output = &config.output;
    let outputs = [
        Some(output.protein_matrix.as_path()),
        output.export_peptides.as_deref(),
        output.export_unnormalized_peptides.as_deref(),
        output.export_unimputed.as_deref(),
        output.export_ions.as_deref(),
        output.export_precision.as_deref(),
        config.pibaq.evidence_output.as_deref(),
    ];
    let de_outputs = de::de_output_paths(&config.differential_expression, sdrf)?;
    check_output_paths(
        inputs.into_iter().flatten(),
        outputs
            .into_iter()
            .flatten()
            .chain(de_outputs.iter().map(PathBuf::as_path)),
    )
}

pub(crate) fn check_peptide_paths(config: &FeatureToPeptidesConfig) -> Result<()> {
    let input = &config.input;
    let inputs = [
        input.parquet.as_deref(),
        input.sdrf.as_deref(),
        input.run.as_deref(),
        input.fasta.as_deref(),
        config.remove_ids.as_deref(),
    ];
    let parquet = config.save_parquet.then(|| parquet_sibling(&config.output));
    check_output_paths(
        inputs.into_iter().flatten(),
        [Some(config.output.as_path()), parquet.as_deref()]
            .into_iter()
            .flatten(),
    )
}

pub(crate) fn check_site_paths(config: &FeatureToSitesConfig) -> Result<()> {
    check_output_paths(
        [&config.parquet, &config.sdrf, &config.fasta]
            .into_iter()
            .chain(&config.localization)
            .map(PathBuf::as_path),
        [config.output.as_path()],
    )
}
