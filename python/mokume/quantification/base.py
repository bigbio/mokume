"""
Base class for protein quantification methods.

This module provides an abstract base class that all quantification methods
should inherit from.
"""

from abc import ABC, abstractmethod
from typing import Optional

import pandas as pd

from mokume.core.constants import (
    PROTEIN_NAME,
    PEPTIDE_CANONICAL,
    NORM_INTENSITY,
    SAMPLE_ID,
)


class ProteinQuantificationMethod(ABC):
    """
    Abstract base class for protein quantification methods.

    All quantification methods (piBAQ, Top3, TopN, MaxLFQ, etc.) should
    inherit from this class and implement the required methods.

    All methods produce a standard output column named 'Intensity'.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the name of the quantification method."""
        pass

    @property
    def input_level(self) -> str:
        """Return the data level this method consumes.

        Used by the pipeline runner (``FLOW_DISPATCH``) to select the
        appropriate flow. Defaults to ``"peptides"`` for methods that
        operate on assembled, normalized peptide intensities (piBAQ, TopN,
        sum, median). Subclasses override this to declare a different
        level (e.g. ``"psms"`` for ratio, ``"peptides_raw"`` for DirectLFQ).

        Must be one of the values in
        :data:`mokume.core.registry.VALID_INPUT_LEVELS`.
        """
        return "peptides"

    @abstractmethod
    def quantify(
        self,
        peptide_df: pd.DataFrame,
        protein_column: str = PROTEIN_NAME,
        peptide_column: str = PEPTIDE_CANONICAL,
        intensity_column: str = NORM_INTENSITY,
        sample_column: str = SAMPLE_ID,
        run_column: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Quantify proteins from peptide intensities.

        Parameters
        ----------
        peptide_df : pd.DataFrame
            DataFrame containing peptide-level data.
        protein_column : str
            Column name for protein identifiers.
        peptide_column : str
            Column name for peptide sequences.
        intensity_column : str
            Column name for intensity values.
        sample_column : str
            Column name for sample identifiers.
        run_column : str, optional
            Column name for run identifiers. If provided, quantification
            is performed at the run level instead of sample level.
            This enables run-level aggregation similar to DIA-NN's approach.

        Returns
        -------
        pd.DataFrame
            DataFrame containing protein-level quantification values.
            If run_column is provided, the result will contain both
            sample and run identifiers.
        """
        pass

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}()"


# Back-compat alias: main-derived runner/flows import QuantificationMethod
QuantificationMethod = ProteinQuantificationMethod
