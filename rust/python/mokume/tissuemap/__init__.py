"""TissueMap — per-dataset tissue proteome analysis pipeline."""

import os
import sys
import types

os.environ.setdefault("MPLBACKEND", "Agg")


class _CallablePackage(types.ModuleType):  # pylint: disable=too-few-public-methods
    """Package type that forwards calls to the ``mokume.tissuemap`` API wrapper.

    Importing this package rebinds the ``tissuemap`` attribute of ``mokume``
    from the wrapper function to the package, so ``mokume.tissuemap(...)``
    calls the package from then on.
    """

    def __call__(self, **kwargs):
        return sys.modules["mokume"]._tissuemap_wrapper(**kwargs)


sys.modules[__name__].__class__ = _CallablePackage
