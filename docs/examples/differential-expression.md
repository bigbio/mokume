# Differential Expression

Test proteins for abundance changes between two conditions. mokume offers several
DE methods — `limma`, `deqms`, `proda`, `limrots`, `rots`, a top-k `ensemble`, and
`auto` (pick a method from the data shape) — reachable from three surfaces:

- the kernel's `mokume quantify features2proteins` DE flags (single-sourced Rust);
- the wheel's matrix-level `mokume.differential_expression` call, which runs the
  same Rust methods on an in-memory protein matrix;
- the Mokume Plugin, which binds traceable evidence and evaluates bounded
  preprocessing + DE candidates through the Rust kernel.

## (a) Kernel DE via `mokume quantify features2proteins`

The kernel quantifies, then runs DE per contrast and writes one CSV per contrast
(named from `--de-output`). A contrast is written `GroupA vs GroupB` (or
`GroupA-GroupB`); the group names must be **conditions that appear in your SDRF**.

=== "CLI"

    ```bash
    # One inline contrast, limma, one result CSV per contrast
    mokume quantify features2proteins \
        -p features.parquet \
        -o proteins.csv \
        -s experiment.sdrf.tsv \
        --quant-method maxlfq \
        --de-contrast "NASH" "HL" \
        --de-method limma \
        --de-fdr-method bh \
        --de-output de_results.csv

    # Many contrasts from a TSV file (columns: group1<TAB>group2)
    mokume quantify features2proteins \
        -p features.parquet \
        -o proteins.csv \
        -s experiment.sdrf.tsv \
        --de-contrast-file contrasts.tsv \
        --de-method ensemble \
        --de-output de_results.csv
    ```

    The contrasts file is a tab-separated table with `group1` and `group2`
    header columns (each `<TAB>` below is a literal tab character):

    ```text
    group1<TAB>group2
    NASH<TAB>HL
    Steatosis<TAB>HL
    ```

=== "Python (wheel)"

    ```python
    import mokume

    # de_contrast takes a list of two-item condition pairs.
    mokume.features2proteins(
        parquet="features.parquet",
        output="proteins.csv",
        sdrf="experiment.sdrf.tsv",
        quant_method="maxlfq",
        de_contrast=[("NASH", "HL")],
        de_method="limma",
        de_fdr_method="bh",
        de_output="de_results.csv",
    )

    # Or point at a group1/group2 TSV instead of inline contrasts.
    mokume.features2proteins(
        parquet="features.parquet",
        output="proteins.csv",
        sdrf="experiment.sdrf.tsv",
        de_contrast_file="contrasts.tsv",
        de_method="ensemble",
        de_output="de_results.csv",
    )
    ```

!!! note "The shipped fixture is too small for a real contrast"

    `PXD020192.sdrf.tsv` spreads its 10 samples over six tissues with one or two
    samples each, so no protein in the 500-feature slice is testable between two
    of its conditions. The commands above use the same illustrative `NASH`/`HL`
    labels as the [Quick Start](../quickstart.md); swap in condition names from
    your own SDRF. To run DE end-to-end against the fixture, use the matrix-level
    call below, where you assign the sample groups yourself.

The kernel writes one CSV per contrast. The leading columns are shared across
methods (`ProteinName`, `log2FC`, `pvalue`, `adj_pvalue`, `significance`); later
columns are method-specific. See
[Computed Values](../reference/computed-values.md#differential-expression-columns)
for the full column reference.

## (b) Matrix-level DE from Python

`mokume.differential_expression` runs the same Rust DE methods on an in-memory
protein matrix, so you control the sample-to-condition mapping. The matrix holds
linear intensities, one row per protein; the first `n_a` columns are group A
and the next `n_b` columns are group B. This runs fully against the fixture.

=== "Python (wheel)"

    ```python
    import mokume
    import pandas as pd

    # 1. Quantify to a wide protein matrix (ProteinName + one column per sample).
    mokume.features2proteins(
        parquet="rust/tests/example/feature_wide.parquet",
        output="proteins_maxlfq.csv",
        sdrf="rust/tests/example/PXD020192.sdrf.tsv",
        quant_method="maxlfq",
    )
    proteins = pd.read_csv("proteins_maxlfq.csv")

    # 2. Split the 10 fixture samples into two demo groups; use your real
    #    conditions in practice. Missing cells stay NaN.
    samples = list(proteins.columns[1:])
    n_a = len(samples) // 2
    n_b = len(samples) - n_a

    # 3. Run one contrast with the method you want.
    rows = mokume.differential_expression(
        proteins["ProteinName"],
        proteins[samples].to_numpy().tolist(),
        n_a,
        n_b,
        "limma",
        condition_a="groupA",
        condition_b="groupB",
    )
    result = pd.DataFrame(rows)
    print(result[["ProteinName", "log2FC", "pvalue", "adj_pvalue", "significance"]])
    ```

    On the fixture only one protein is observed often enough in both groups, so
    the result has a single row:

    ```text
      ProteinName    log2FC   pvalue  adj_pvalue significance
    0      P09382 -0.247486  0.43955     0.43955    Unchanged
    ```

Swap `"limma"` for `"rots"` or `"proda"` to use a different test.
`"limrots"` needs a complete matrix, so impute first with
`mokume.impute_matrix`. `"deqms"` and the default `"ensemble"`, whose members
include DEqMS, also need `peptide_counts=[...]`, one positive count per protein
row. Each call returns a list of dictionaries whose keys are
the result columns of the matching kernel table, starting with `ProteinName`,
`log2FC`, `pvalue`, and `adj_pvalue`. See
[Python API](../reference/python-api.md#matrix-level-compute) for every option.

## (c) Mokume Plugin

Install `mokume[plugin]` and the [Mokume Plugin](../user-guide/agentic-plugin.md),
then ask the host to use `$mokume:analyze-proteomics`. Provide absolute paths
for the protein matrix, SDRF, and output directory plus the contrast and known
acquisition metadata.

The plugin first calls `mokume.inspect_dataset` with the requested two-condition
contrast. It returns a typed profile scoped to those conditions, policy
diagnostics, compatible benchmark evidence, and a candidate contract.
The host then sends an exact recommendation block to
`mokume.evaluate_recommendation`, which validates it and runs the Rust-backed
normalization, imputation, and DE methods.

Supply a ground-truth protein list for a spike-in benchmark to enable Score A
ranking. Without ground truth, the result is exploratory and unranked: no
candidate is labelled best.
