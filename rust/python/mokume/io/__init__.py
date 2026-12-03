"""FASTA utilities, loaded on demand to keep pyOpenMS optional."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .fasta import load_fasta


def __getattr__(name):
    if name == "load_fasta":
        from mokume.io import fasta

        return fasta.load_fasta
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["load_fasta"]
