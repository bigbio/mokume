//! PyO3 bindings exposing the mokume Rust compute kernel to Python.
//!
//! maturin builds this crate into the `mokume._mokume` extension module that the
//! `rust/python/mokume/` package imports. It is the FFI boundary between the Rust
//! compute crates and the Python periphery (plotting / tissue maps / reports).
//!
//! The compute commands are reached through [`mokume_command::run_from_args`], so
//! clap parsing and dispatch stay single-sourced. The Python layer in
//! `rust/python/mokume/` builds the argument vector from ergonomic keyword arguments.

use std::collections::{HashMap, HashSet};

use mokume_core::{DifferentialExpressionConfig, ImputationConfig};
use mokume_pipeline::MatrixDifferentialExpressionResults;
use mokume_pipeline::{PibaqDigest, PibaqDigestProvenance};
use mokume_stats::batch::{ComBatParams, combat};
use mokume_stats::de::{
    AdaptiveFdrMethod, AppliedFdrMethod, DeResult, EnsembleResult, Significance, adaptive_adjust,
    bh_adjust, estimate_pi0,
};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// The mokume version string (the crate's compile-time version).
#[pyfunction]
fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// Run a mokume command in-process from an argument vector (no subprocess).
///
/// `args` is the subcommand and its flags WITHOUT the program name, for example
/// `["quantify", "features2proteins", "--parquet", "x.parquet", "--output", "y.csv"]`. A
/// parse or runtime error is raised as a Python `RuntimeError` rather than
/// exiting the interpreter.
#[pyfunction]
fn run(args: Vec<String>) -> PyResult<()> {
    // clap's `parse_from` expects argv[0] to be the program name.
    let mut argv = Vec::with_capacity(args.len() + 1);
    argv.push("mokume".to_string());
    argv.extend(args);
    mokume_command::run_from_args(argv).map_err(|error| PyRuntimeError::new_err(error.to_string()))
}

/// Return the machine-readable Rust command schema as JSON.
#[pyfunction]
fn command_schema() -> PyResult<String> {
    mokume_command::command_schema_json()
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))
}

/// Parse an argv vector without dispatching or executing the command.
#[pyfunction]
fn validate_args(args: Vec<String>) -> PyResult<()> {
    let mut argv = Vec::with_capacity(args.len() + 1);
    argv.push("mokume".to_string());
    argv.extend(args);
    mokume_command::validate_args(argv).map_err(|error| PyRuntimeError::new_err(error.to_string()))
}

/// Return the runtime pyOpenMS digestion request for a parsed piBAQ command.
#[pyfunction]
fn pibaq_digest_request(args: Vec<String>) -> Option<(String, String, usize, usize, usize)> {
    let mut argv = Vec::with_capacity(args.len() + 1);
    argv.push("mokume".to_string());
    argv.extend(args);
    mokume_command::pibaq_digest_request_from_args(argv).map(|request| {
        (
            request.fasta.to_string_lossy().into_owned(),
            request.enzyme,
            request.min_aa,
            request.max_aa,
            request.missed_cleavages,
        )
    })
}

type PibaqDigestProvenanceTuple = (String, String, String, usize, usize, usize);

fn runtime_pibaq_digest(
    accession_peptides: HashMap<String, HashSet<String>>,
    provenance: PibaqDigestProvenanceTuple,
) -> PibaqDigest {
    let (pyopenms_version, enzyme, catalog_hash, min_aa, max_aa, missed_cleavages) = provenance;
    PibaqDigest {
        accession_peptides,
        provenance: PibaqDigestProvenance {
            pyopenms_version,
            enzyme,
            catalog_hash,
            min_aa,
            max_aa,
            missed_cleavages,
        },
    }
}

/// Run a parsed command with a complete runtime pyOpenMS theoretical-peptide map.
#[pyfunction]
fn run_with_pibaq_digest(
    args: Vec<String>,
    accession_peptides: HashMap<String, HashSet<String>>,
    provenance: PibaqDigestProvenanceTuple,
) -> PyResult<()> {
    let mut argv = Vec::with_capacity(args.len() + 1);
    argv.push("mokume".to_string());
    argv.extend(args);
    let digest = runtime_pibaq_digest(accession_peptides, provenance);
    mokume_command::run_from_args_with_pibaq_digest(argv, digest)
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))
}

/// Run a mokume command as a CLI and return the process exit code.
///
/// This backs the `mokume` console script (`mokume.__main__:main`). Unlike
/// [`run`], it never raises: clap help/version are printed to stdout (exit code
/// 0), usage errors to stderr (exit code 2), and a runtime failure prints the
/// error and returns 1 without exiting the process, so the caller decides via
/// `sys.exit`.
#[pyfunction]
fn run_cli(args: Vec<String>) -> i32 {
    let mut argv = Vec::with_capacity(args.len() + 1);
    argv.push("mokume".to_string());
    argv.extend(args);
    mokume_command::run_cli_from_args(argv)
}

/// Run a CLI command with a complete runtime pyOpenMS theoretical-peptide map.
#[pyfunction]
fn run_cli_with_pibaq_digest(
    args: Vec<String>,
    accession_peptides: HashMap<String, HashSet<String>>,
    provenance: PibaqDigestProvenanceTuple,
) -> i32 {
    let mut argv = Vec::with_capacity(args.len() + 1);
    argv.push("mokume".to_string());
    argv.extend(args);
    let digest = runtime_pibaq_digest(accession_peptides, provenance);
    mokume_command::run_cli_from_args_with_pibaq_digest(argv, digest)
}

/// Adjust p-values with `bh`, or with `bky`/`storey`, which fall back to BH
/// when the pi0 estimate is unreliable. Non-finite p-values stay NaN; finite
/// ones must lie in `[0, 1]`. Returns the adjusted values and the method
/// actually applied.
#[pyfunction(name = "adjust_pvalues", signature = (pvalues, method, alpha=0.05))]
fn adjust_pvalues_py(
    pvalues: Vec<f64>,
    method: &str,
    alpha: f64,
) -> PyResult<(Vec<f64>, &'static str)> {
    check_pvalue_range(&pvalues)?;
    let (adjusted, applied) = match method {
        "bh" => (bh_adjust(&pvalues), AppliedFdrMethod::Bh),
        "bky" => adaptive_adjust(&pvalues, AdaptiveFdrMethod::Bky, alpha),
        "storey" => adaptive_adjust(&pvalues, AdaptiveFdrMethod::Storey, alpha),
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown FDR method {other:?}; expected bh, bky or storey"
            )));
        }
    };
    let applied = match applied {
        AppliedFdrMethod::Bh => "bh",
        AppliedFdrMethod::Bky => "bky",
        AppliedFdrMethod::Storey => "storey",
    };
    Ok((adjusted, applied))
}

/// Storey's pi0 over the finite p-values, which must lie in `[0, 1]`, or
/// `1.0` when there are none.
#[pyfunction(name = "estimate_pi0")]
fn estimate_pi0_py(pvalues: Vec<f64>) -> PyResult<f64> {
    check_pvalue_range(&pvalues)?;
    let finite = pvalues
        .into_iter()
        .filter(|value| value.is_finite())
        .collect::<Vec<_>>();
    Ok(if finite.is_empty() {
        1.0
    } else {
        estimate_pi0(&finite)
    })
}

fn check_pvalue_range(pvalues: &[f64]) -> PyResult<()> {
    if pvalues
        .iter()
        .any(|value| value.is_finite() && !(0.0..=1.0).contains(value))
    {
        return Err(PyValueError::new_err("p-values must lie in [0, 1]"));
    }
    Ok(())
}

/// Parametric ComBat without covariates on a feature x sample matrix whose
/// missing cells are `NaN` and stay missing; `batch[n]` is the batch code of
/// sample `n`.
#[pyfunction(name = "combat_matrix")]
fn combat_matrix_py(
    py: Python<'_>,
    values: Vec<Vec<f64>>,
    batch: Vec<usize>,
) -> PyResult<Vec<Vec<f64>>> {
    if values.iter().any(|row| row.len() != batch.len()) {
        return Err(PyValueError::new_err(
            "every matrix row needs one value per batch code",
        ));
    }
    if values.iter().flatten().any(|value| value.is_infinite()) {
        return Err(PyValueError::new_err("matrix values must be finite or NaN"));
    }
    Ok(py.detach(move || combat(&values, &batch, None, ComBatParams::default())))
}

/// Normalize a row-major linear-intensity matrix with the Rust kernel.
#[pyfunction(name = "normalize_matrix", signature = (values, method, sample_names=None, threads=None))]
fn normalize_matrix_py(
    py: Python<'_>,
    values: Vec<Vec<Option<f64>>>,
    method: String,
    sample_names: Option<Vec<String>>,
    threads: Option<usize>,
) -> PyResult<Vec<Vec<Option<f64>>>> {
    let matrix = decode_matrix(values);
    let width = matrix.first().map_or(0, Vec::len);
    let names = sample_names.unwrap_or_else(|| {
        (0..width)
            .map(|column| format!("sample_{column}"))
            .collect()
    });
    let normalized =
        py.detach(move || mokume_pipeline::normalize_matrix(&matrix, &names, &method, threads));
    normalized
        .map(encode_matrix)
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))
}

#[pyfunction(
    name = "impute_matrix",
    signature = (values, method, options=None)
)]
/// Impute a row-major linear-intensity matrix with the Rust kernel.
fn impute_matrix_py(
    py: Python<'_>,
    values: Vec<Vec<Option<f64>>>,
    method: String,
    options: Option<&Bound<'_, PyDict>>,
) -> PyResult<Vec<Vec<Option<f64>>>> {
    let options = ImputationOptions::from_dict(options)?;
    options.validate_for_method(&method)?;
    let matrix = decode_matrix(values);
    let config = ImputationConfig {
        enabled: !matches!(method.trim().to_ascii_lowercase().as_str(), "" | "none"),
        method,
        quantile: options.quantile,
        n_neighbors: options.n_neighbors,
        seed: options.seed,
        tune_sigma: options.tune_sigma,
    };
    let imputed =
        py.detach(move || mokume_pipeline::impute_matrix(&matrix, &config, options.threads));
    imputed
        .map(encode_matrix)
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))
}

struct ImputationOptions {
    quantile: f64,
    n_neighbors: usize,
    seed: u64,
    tune_sigma: f64,
    threads: Option<usize>,
    quantile_supplied: bool,
    n_neighbors_supplied: bool,
    stochastic_supplied: bool,
}

impl ImputationOptions {
    fn from_dict(options: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let defaults = ImputationConfig::default();
        let mut parsed = Self {
            quantile: defaults.quantile,
            n_neighbors: defaults.n_neighbors,
            seed: defaults.seed,
            tune_sigma: defaults.tune_sigma,
            threads: None,
            quantile_supplied: false,
            n_neighbors_supplied: false,
            stochastic_supplied: false,
        };
        let Some(options) = options else {
            return Ok(parsed);
        };
        for (key, value) in options.iter() {
            parsed.set(&key.extract::<String>()?, &value)?;
        }
        Ok(parsed)
    }

    fn set(&mut self, key: &str, value: &Bound<'_, PyAny>) -> PyResult<()> {
        match key {
            "quantile" => {
                self.quantile = value.extract()?;
                self.quantile_supplied = true;
            }
            "n_neighbors" => {
                self.n_neighbors = value.extract()?;
                self.n_neighbors_supplied = true;
            }
            "seed" => {
                self.seed = value.extract()?;
                self.stochastic_supplied = true;
            }
            "tune_sigma" => {
                self.tune_sigma = value.extract()?;
                self.stochastic_supplied = true;
            }
            "threads" => self.threads = value.extract()?,
            _ => {
                return Err(PyTypeError::new_err(format!(
                    "unknown imputation option `{key}`"
                )));
            }
        }
        Ok(())
    }

    fn validate_for_method(&self, method: &str) -> PyResult<()> {
        let method = method.trim().to_ascii_lowercase();
        if self.quantile_supplied && !matches!(method.as_str(), "mindet" | "minprob") {
            return Err(PyTypeError::new_err(
                "`quantile` only applies to mindet/minprob imputation",
            ));
        }
        if self.stochastic_supplied && !matches!(method.as_str(), "minprob" | "qrilc") {
            return Err(PyTypeError::new_err(
                "`seed` and `tune_sigma` only apply to minprob/qrilc imputation",
            ));
        }
        if self.n_neighbors_supplied && !matches!(method.as_str(), "knn" | "seqknn") {
            return Err(PyTypeError::new_err(
                "`n_neighbors` only applies to knn/seqknn imputation",
            ));
        }
        Ok(())
    }
}

#[pyfunction(
    name = "differential_expression",
    signature = (proteins, values, n_a, n_b, method, options=None)
)]
/// Run one two-group DE comparison on a row-major linear-intensity matrix.
fn differential_expression_py(
    py: Python<'_>,
    proteins: Vec<String>,
    values: Vec<Vec<Option<f64>>>,
    n_a: usize,
    n_b: usize,
    method: String,
    options: Option<&Bound<'_, PyDict>>,
) -> PyResult<Vec<Py<PyDict>>> {
    let options = DifferentialExpressionOptions::from_dict(options)?;
    options.validate_for_method(&method)?;
    let matrix = decode_matrix(values);
    let count_by_protein = peptide_count_map(&proteins, options.peptide_counts.as_deref());
    let config = differential_expression_config(&method, &options);
    let peptide_counts = options.peptide_counts;
    let precision = options.precision.map(decode_matrix);
    let threads = options.threads;
    let condition_a = options.condition_a;
    let condition_b = options.condition_b;
    let results = py.detach(move || {
        let inputs = mokume_pipeline::MatrixDeInputs {
            peptide_counts: peptide_counts.as_deref(),
            precision: precision.as_deref(),
        };
        mokume_pipeline::differential_expression_matrix(
            &proteins, &matrix, n_a, n_b, inputs, &config, threads,
        )
    });
    match results.map_err(|error| PyRuntimeError::new_err(error.to_string()))? {
        MatrixDifferentialExpressionResults::Standard(rows) => standard_rows_to_python(
            py,
            rows,
            &method,
            count_by_protein.as_ref(),
            &condition_a,
            &condition_b,
        ),
        MatrixDifferentialExpressionResults::Ensemble(rows) => ensemble_rows_to_python(py, rows),
    }
}

fn peptide_count_map(proteins: &[String], counts: Option<&[f64]>) -> Option<HashMap<String, f64>> {
    counts.map(|counts| {
        proteins
            .iter()
            .cloned()
            .zip(counts.iter().copied())
            .collect()
    })
}

fn differential_expression_config(
    method: &str,
    options: &DifferentialExpressionOptions,
) -> DifferentialExpressionConfig {
    DifferentialExpressionConfig {
        enabled: true,
        contrasts: None,
        contrasts_file: None,
        method: method.to_owned(),
        ensemble_methods: options.ensemble_methods.clone(),
        ensemble_min_k: options.ensemble_min_k,
        log2fc_threshold: options.log2fc_threshold,
        effect_size_gate: options.effect_size_gate.clone(),
        fdr_threshold: options.fdr_threshold,
        fdr_method: options.fdr_method.clone(),
        output: None,
        covariates: Vec::new(),
        block: None,
        precision_weights: options.precision.is_some(),
    }
}

struct DifferentialExpressionOptions {
    peptide_counts: Option<Vec<f64>>,
    precision: Option<Vec<Vec<Option<f64>>>>,
    ensemble_methods: Option<Vec<String>>,
    ensemble_min_k: usize,
    log2fc_threshold: f64,
    effect_size_gate: Option<String>,
    fdr_threshold: f64,
    fdr_method: String,
    condition_a: String,
    condition_b: String,
    threads: Option<usize>,
    ensemble_min_k_supplied: bool,
    fdr_method_supplied: bool,
}

impl DifferentialExpressionOptions {
    fn from_dict(options: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let defaults = DifferentialExpressionConfig::default();
        let mut parsed = Self {
            peptide_counts: None,
            precision: None,
            ensemble_methods: None,
            ensemble_min_k: defaults.ensemble_min_k,
            log2fc_threshold: defaults.log2fc_threshold,
            effect_size_gate: None,
            fdr_threshold: defaults.fdr_threshold,
            fdr_method: defaults.fdr_method,
            condition_a: "A".to_owned(),
            condition_b: "B".to_owned(),
            threads: None,
            ensemble_min_k_supplied: false,
            fdr_method_supplied: false,
        };
        let Some(options) = options else {
            return Ok(parsed);
        };
        for (key, value) in options.iter() {
            parsed.set(&key.extract::<String>()?, &value)?;
        }
        Ok(parsed)
    }

    fn set(&mut self, key: &str, value: &Bound<'_, PyAny>) -> PyResult<()> {
        match key {
            "peptide_counts" => self.peptide_counts = value.extract()?,
            "precision" => self.precision = value.extract()?,
            "ensemble_methods" => self.ensemble_methods = value.extract()?,
            "ensemble_min_k" => {
                self.ensemble_min_k = value.extract()?;
                self.ensemble_min_k_supplied = true;
            }
            "log2fc_threshold" => self.log2fc_threshold = value.extract()?,
            "effect_size_gate" => self.effect_size_gate = value.extract()?,
            "fdr_threshold" => self.fdr_threshold = value.extract()?,
            "fdr_method" => {
                self.fdr_method = value.extract()?;
                self.fdr_method_supplied = true;
            }
            "condition_a" => self.condition_a = value.extract()?,
            "condition_b" => self.condition_b = value.extract()?,
            "threads" => self.threads = value.extract()?,
            _ => {
                return Err(PyTypeError::new_err(format!(
                    "unknown differential-expression option `{key}`"
                )));
            }
        }
        Ok(())
    }

    fn validate_for_method(&self, method: &str) -> PyResult<()> {
        let method = method.trim().to_ascii_lowercase();
        if self.ensemble_min_k_supplied && method != "ensemble" {
            return Err(PyTypeError::new_err(
                "`ensemble_min_k` only applies to ensemble DE",
            ));
        }
        if self.fdr_method_supplied && matches!(method.as_str(), "rots" | "limrots") {
            return Err(PyTypeError::new_err(format!(
                "`fdr_method` does not apply to {method}, which retains its permutation FDR"
            )));
        }
        Ok(())
    }
}

fn decode_matrix(values: Vec<Vec<Option<f64>>>) -> Vec<Vec<f64>> {
    values
        .into_iter()
        .map(|row| {
            row.into_iter()
                .map(|value| value.unwrap_or(f64::NAN))
                .collect()
        })
        .collect()
}

fn encode_matrix(values: Vec<Vec<f64>>) -> Vec<Vec<Option<f64>>> {
    values
        .into_iter()
        .map(|row| {
            row.into_iter()
                .map(|value| value.is_finite().then_some(value))
                .collect()
        })
        .collect()
}

fn standard_rows_to_python(
    py: Python<'_>,
    rows: Vec<DeResult>,
    method: &str,
    count_by_protein: Option<&HashMap<String, f64>>,
    condition_a: &str,
    condition_b: &str,
) -> PyResult<Vec<Py<PyDict>>> {
    let method = method.trim().to_ascii_lowercase();
    rows.into_iter()
        .map(|row| {
            let output = PyDict::new(py);
            output.set_item("ProteinName", &row.protein)?;
            output.set_item("log2FC", row.log2_fold_change)?;
            output.set_item("pvalue", row.p_value)?;
            output.set_item("adj_pvalue", row.adj_p_value)?;
            set_standard_method_fields(&output, &row, &method, count_by_protein)?;
            output.set_item(format!("mean_{condition_a}"), row.mean_a)?;
            output.set_item(format!("mean_{condition_b}"), row.mean_b)?;
            output.set_item("n_a", row.n_a)?;
            output.set_item("n_b", row.n_b)?;
            output.set_item("significance", significance_label(row.significance))?;
            Ok(output.unbind())
        })
        .collect()
}

fn set_standard_method_fields(
    output: &Bound<'_, PyDict>,
    row: &DeResult,
    method: &str,
    count_by_protein: Option<&HashMap<String, f64>>,
) -> PyResult<()> {
    match method {
        "limma" => {
            output.set_item("t_stat", row.t_statistic)?;
            output.set_item("AveExpr", row.ave_expr)?;
            output.set_item("B", row.b)
        }
        "deqms" => {
            output.set_item("sca_t", row.t_statistic)?;
            output.set_item("sca_pvalue", row.p_value)?;
            output.set_item("sca_adj_pvalue", row.adj_p_value)?;
            output.set_item(
                "peptide_count",
                count_by_protein
                    .and_then(|counts| counts.get(&row.protein))
                    .copied()
                    .unwrap_or(1.0),
            )?;
            output.set_item("log_pvalue", row.log_p_value)
        }
        "rots" => output.set_item("d_stat", row.t_statistic),
        _ => output.set_item("t_stat", row.t_statistic),
    }
}

fn ensemble_rows_to_python(py: Python<'_>, rows: Vec<EnsembleResult>) -> PyResult<Vec<Py<PyDict>>> {
    rows.into_iter()
        .map(|row| {
            let output = PyDict::new(py);
            output.set_item("ProteinName", row.protein)?;
            output.set_item("log2FC", row.log2_fold_change)?;
            output.set_item("pvalue", row.p_value)?;
            output.set_item("n_methods_up", row.n_methods_up)?;
            output.set_item("n_methods_down", row.n_methods_down)?;
            output.set_item("methods_significant", row.methods_significant)?;
            output.set_item("adj_pvalue", row.adj_p_value)?;
            output.set_item("significance", significance_label(row.significance))?;
            Ok(output.unbind())
        })
        .collect()
}

fn significance_label(significance: Significance) -> &'static str {
    match significance {
        Significance::Up => "UP",
        Significance::Down => "DOWN",
        Significance::Unchanged => "Unchanged",
        Significance::NotTested => "NotTested",
    }
}

fn register_pibaq_functions(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(pibaq_digest_request, module)?)?;
    module.add_function(wrap_pyfunction!(run_with_pibaq_digest, module)?)?;
    module.add_function(wrap_pyfunction!(run_cli_with_pibaq_digest, module)?)?;
    Ok(())
}

fn register_command_functions(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(version, module)?)?;
    module.add_function(wrap_pyfunction!(run, module)?)?;
    module.add_function(wrap_pyfunction!(run_cli, module)?)?;
    module.add_function(wrap_pyfunction!(command_schema, module)?)?;
    module.add_function(wrap_pyfunction!(validate_args, module)?)?;
    Ok(())
}

/// The `mokume._mokume` extension module.
#[pymodule]
fn _mokume(module: &Bound<'_, PyModule>) -> PyResult<()> {
    register_command_functions(module)?;
    register_pibaq_functions(module)?;
    module.add_function(wrap_pyfunction!(normalize_matrix_py, module)?)?;
    module.add_function(wrap_pyfunction!(impute_matrix_py, module)?)?;
    module.add_function(wrap_pyfunction!(differential_expression_py, module)?)?;
    module.add_function(wrap_pyfunction!(adjust_pvalues_py, module)?)?;
    module.add_function(wrap_pyfunction!(estimate_pi0_py, module)?)?;
    module.add_function(wrap_pyfunction!(combat_matrix_py, module)?)?;
    Ok(())
}
