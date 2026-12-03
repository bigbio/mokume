# QC and Comparison Reports

Two HTML reports summarize protein matrices the kernel wrote. Both live in the
`analysis` extra:

```bash
pip install "mokume[analysis]"   # numpy, pandas, scipy, scikit-learn
```

- `mokume.qc_report` — single-matrix QC HTML report
- `mokume.workflow_comparison` — multi-workflow comparison HTML report

## `mokume.qc_report` — single-matrix QC report

Builds an interactive QC HTML report from one protein matrix: PCA,
silhouette, variance decomposition, CV, missing-value, and DE-quality metrics.
`sdrf` supplies the sample &rarr; condition grouping; `de_results` is an optional
DE result CSV. Returns the output path.

```python
import mokume

mokume.qc_report(
    protein_matrix="proteins.csv",
    sdrf="experiment.sdrf.tsv",
    output="qc.html",
)
```

## `mokume.workflow_comparison` — multi-workflow comparison report

Builds an HTML report comparing several quantification workflows. `workflows` is
a list of dicts, one per workflow, each with a `name` and either a `protein_df`
(DataFrame) or a `protein_matrix` (CSV path); plus optional `de_results`,
`sample_to_condition` or `sdrf`, and `is_log2`. Returns the output path.

```python
import mokume

mokume.workflow_comparison(
    workflows=[
        {"name": "maxlfq", "protein_matrix": "maxlfq.csv", "sdrf": "x.sdrf.tsv"},
        {"name": "pibaq",   "protein_matrix": "pibaq.csv",   "sdrf": "x.sdrf.tsv"},
    ],
    output="comparison.html",
)
```

## Why these stay in Python

The QC and workflow-comparison reports were never a Rust porting target — they
summarize and visualize the kernel's output rather than computing the
single-sourced numbers.
