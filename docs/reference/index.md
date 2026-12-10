# Reference

Reference documentation for the `mokume` CLI, Python API, output columns, and
periphery workflows.

## [CLI Reference](cli.md)

The Rust-native compute commands and Python periphery commands exposed by
`pip install mokume`, with their options and dependency extras.

## [Python API](python-api.md)

The Python API exposed by `pip install mokume`: in-process compute wrappers
(`mokume.features2proteins(...)`, `mokume.run([...])`, ...), matrix-level Rust
calls (`normalize_matrix`, `impute_matrix`, `differential_expression`), and the
Python periphery functions (t-SNE, tissue maps, DE plots, interactive reports,
QC).

## [Computed Values](computed-values.md)

Column names and formulas for all output values (piBAQ, TopN, MaxLFQ, TPA, CopyNumber, etc.).
