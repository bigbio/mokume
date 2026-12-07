"""File-oriented piBAQ wrapper with optional QC plotting."""

import importlib
import inspect
from types import ModuleType
from typing import Mapping, Sequence

from mokume.core.constants import PIBAQ, PIBAQ_PPB
from mokume.core.logger import get_logger, log_execution_time
from mokume.plotting import is_plotting_available

logger = get_logger("mokume.quantification.pibaq")


def _public_signature(
    positional_names: Sequence[str], defaults: Mapping[str, object]
) -> inspect.Signature:
    """Build an inspectable signature for a static-analysis-friendly wrapper."""
    parameters = [
        inspect.Parameter(name, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        for name in positional_names
    ]
    parameters.extend(
        inspect.Parameter(
            name,
            inspect.Parameter.KEYWORD_ONLY,
            default=default,
        )
        for name, default in defaults.items()
    )
    return inspect.Signature(parameters)


def _bind(
    signature: inspect.Signature,
    args: Sequence[object],
    kwargs: Mapping[str, object],
) -> dict[str, object]:
    """Validate a compatibility call and materialize its defaults."""
    bound = signature.bind(*args, **kwargs)
    bound.apply_defaults()
    return dict(bound.arguments)


_PEPTIDES_SIGNATURE = _public_signature(
    "fasta peptides enzyme normalize min_aa max_aa tpa ruler ploidy cpc "
    "organism output verbose qc_report".split(),
    {
        "families_yaml": None,
        "min_shared": 2,
        "min_anchors": 1,
        "high_anchor_threshold": 3,
    },
)


def _native_pibaq_options(bound: Mapping[str, object]) -> dict[str, object]:
    """Translate the legacy Python call into native command options."""
    names = (
        "fasta peptides enzyme normalize min_aa max_aa tpa ruler ploidy cpc "
        "organism output min_shared min_anchors high_anchor_threshold"
    ).split()
    options = {name: bound[name] for name in names}
    options["quant_method"] = "pibaq"
    ruler_values = (bound["ploidy"], bound["cpc"], bound["organism"])
    if not bound["ruler"] and (
        ruler_values == (2, 200, "human")
        or (ruler_values[0] == 0 and ruler_values[1] == 0 and not ruler_values[2])
    ):
        # The 0.1 contract accepted the CLI defaults or zero sentinels without the
        # ruler; the native command rejects ruler values unless --ruler is set.
        options.update(ploidy=None, cpc=None, organism=None)
    if bound["families_yaml"] is not None:
        options["families"] = bound["families_yaml"]
    return options


def _render_native_qc(module: ModuleType, bound: Mapping[str, object]) -> None:
    """Render the legacy verbose report from the native result table."""
    if not bound["verbose"]:
        return
    if not is_plotting_available():
        logger.warning(
            "QC report skipped: plotting dependencies not installed. "
            "Install: pip install mokume[analysis]"
        )
        return
    qc_report = getattr(module, "peptides2protein_qc")
    qc_report(
        protein_table=bound["output"],
        qc_report=bound["qc_report"],
        plot_column=PIBAQ_PPB if bound["normalize"] else PIBAQ,
        tpa=bound["tpa"],
        ruler=bound["ruler"],
    )


@log_execution_time(logger)
def peptides_to_protein(*args: object, **kwargs: object) -> None:
    """Run the legacy file-oriented entrypoint through native Rust piBAQ."""
    bound = _bind(_PEPTIDES_SIGNATURE, args, kwargs)
    module = importlib.import_module("mokume")
    getattr(module, "peptides2protein")(**_native_pibaq_options(bound))
    _render_native_qc(module, bound)


peptides_to_protein.__signature__ = _PEPTIDES_SIGNATURE
