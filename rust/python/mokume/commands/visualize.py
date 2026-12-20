#!/usr/bin/env python3
"""t-SNE visualization command (``mokume.tsne_visualization``).

A pure-Python periphery command in the mokume wheel: it re-implements no compute
kernel; it reads the protein files and draws the t-SNE plot through the mokume
plotting helpers. Exposed as ``mokume plot tsne`` and in-process as
``mokume.tsne_visualization``.

Run requirements: the ``analysis`` extra (matplotlib + seaborn + scikit-learn):
``pip install mokume[analysis]``.

argv contract:
    --input/-i    PATH   folder that contains the protein files (required)
    --pattern/-p  STR    protein file glob pattern (default: proteins.tsv)
    --output/-o   PATH   destination PDF (required)
"""

from __future__ import annotations

import argparse
import importlib
import sys

from mokume.io._csv import read_identified_csv


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="mokume plot tsne",
        description="Render a t-SNE plot from protein tables.",
    )
    parser.add_argument(
        "-i",
        "--input",
        metavar="<DIR>",
        required=True,
        help="Protein-table directory.",
    )
    parser.add_argument(
        "-p",
        "--pattern",
        metavar="<GLOB>",
        default="proteins.tsv",
        help="Default: proteins.tsv.",
    )
    parser.add_argument(
        "-o",
        "--output",
        metavar="<FILE>",
        required=True,
        help="PDF output.",
    )
    return parser.parse_args(argv)


def _compute_tsne_compat(
    df_pca, n_components=2, perplexity=None, learning_rate=200, n_iter=2000
):
    """Fit a seeded t-SNE embedding across sklearn's iteration-argument rename."""

    import inspect

    import numpy as np
    import pandas as pd
    from sklearn.manifold import TSNE

    iter_kw = "n_iter" if "n_iter" in inspect.signature(TSNE).parameters else "max_iter"
    tsne = TSNE(
        n_components=n_components,
        perplexity=min(30, (len(df_pca) - 1) / 3) if perplexity is None else perplexity,
        learning_rate=learning_rate,
        random_state=0,
        **{iter_kw: n_iter},
    )
    tsne_results = tsne.fit_transform(np.asarray(df_pca))
    tsne_cols = [f"tSNE{i + 1}" for i in range(n_components)]
    df_tsne = pd.DataFrame(data=tsne_results, columns=tsne_cols)
    df_tsne.index = df_pca.index
    return df_tsne


def main(argv: list[str]) -> int:
    args = _parse_args(argv)

    try:
        import glob

        import pandas as pd

        constants = importlib.import_module("mokume.core.constants")
        from mokume.plotting import is_plotting_available
    except ImportError as exc:  # pragma: no cover - environment dependent
        print(
            "error: failed to import mokume plotting dependencies: "
            f"{exc}\nInstall them with: pip install mokume[analysis]",
            file=sys.stderr,
        )
        return 1

    if not is_plotting_available():
        print(
            "error: plotting dependencies (matplotlib, seaborn) are not "
            "installed. Install them with: pip install mokume[analysis]",
            file=sys.stderr,
        )
        return 1

    files = sorted(glob.glob(f"{args.input}/*{args.pattern}"))
    if not files:
        print(
            f"error: no files matched '{args.input}/*{args.pattern}'",
            file=sys.stderr,
        )
        return 1

    total_proteins = _read_proteins(pd, constants, files)
    matrix = total_proteins.pivot_table(
        index=[constants.SAMPLE_ID, "reanalysis"],
        columns=constants.PROTEIN_NAME,
        values=constants.PIBAQ_LOG,
    )
    _render_tsne(matrix, args.output)
    print(f"t-SNE plot written; input shape {total_proteins.shape}", file=sys.stderr)
    return 0


def _read_proteins(pd, constants, files):
    """Combine the piBAQ tables, preserving their protein and sample identifiers."""
    dfs = []
    for path in files:
        reanalysis = (path.split("/")[-1].split("_")[0]).replace("-proteins.tsv", "")
        frame = read_identified_csv(
            path,
            usecols=[constants.PROTEIN_NAME, constants.SAMPLE_ID, constants.PIBAQ_LOG],
            id_columns=(constants.PROTEIN_NAME, constants.SAMPLE_ID),
            sep=None,
            engine="python",
        )
        dfs.append(frame.assign(reanalysis=reanalysis))

    return pd.concat(dfs, ignore_index=True)


def _render_tsne(matrix, output):
    """Validate inputs and render the sample embedding."""
    from mokume.plotting import compute_pca_with_plot, plot_tsne

    normalize_df = matrix.fillna(0)
    n_samples = len(normalize_df)
    if n_samples < 3:
        raise SystemExit(f"t-SNE requires at least 3 samples (found {n_samples})")
    normalize_df = normalize_df.loc[:, normalize_df.nunique() > 1]
    n_features = normalize_df.shape[1]
    if n_features < 2:
        raise SystemExit(
            f"t-SNE requires at least 2 effective features (found {n_features})"
        )
    df_pca = compute_pca_with_plot(
        normalize_df, n_components=min(30, n_samples - 1, n_features)
    )
    df_tsne = _compute_tsne_compat(df_pca)

    batch = df_tsne.index.get_level_values("reanalysis").tolist()
    df_tsne["batch"] = batch

    plot_tsne(df_tsne, "tSNE1", "tSNE2", "batch", output)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
