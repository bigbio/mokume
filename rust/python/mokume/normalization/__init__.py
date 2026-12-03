"""Sample condition lookup."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .irs import detect_condition_from_sdrf


def __getattr__(name):
    if name == "detect_condition_from_sdrf":
        from mokume.normalization import irs

        return irs.detect_condition_from_sdrf
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["detect_condition_from_sdrf"]
