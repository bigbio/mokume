"""Column names and input utilities used by the Python periphery."""

import os

import pandas as pd

PROTEIN_NAME = "ProteinName"
SAMPLE_ID = "SampleID"
PIBAQ = "PiBAQ"
PIBAQ_LOG = "PiBAQLog"
PIBAQ_PPB = "PiBAQPpb"


def get_accession(identifier: str) -> str:
    """
    Get protein accession from the identifier.

    Supports multiple formats:
    - Standard UniProt: ``sp|P12345|PROT_NAME`` or ``tr|Q12345|PROT_NAME`` → ``P12345``
    - UPS database prefix: ``UPS|P02768ups|ALBU_HUMAN_UPS`` → ``P02768ups``
    - Non-standard 2-part: ``P02768ups|ALBU_HUMAN_UPS`` → ``P02768ups``
    - Plain accession: ``O13547`` → ``O13547``

    Parameters
    ----------
    identifier : str
        Protein identifier.

    Returns
    -------
    str
        Protein accession.
    """
    _DB_PREFIXES = {"sp", "tr", "sw", "nxp", "ups"}
    identifier_lst = identifier.split("|")
    if len(identifier_lst) == 1:
        return identifier_lst[0]
    if identifier_lst[0].lower() in _DB_PREFIXES:
        return identifier_lst[1]
    return identifier_lst[0]


def load_sdrf(sdrf_path: str) -> pd.DataFrame:
    """
    Load SDRF TSV as a dataframe.

    Parameters
    ----------
    sdrf_path : str
        Path to SDRF TSV.

    Returns
    -------
    pd.DataFrame
        Loaded SDRF data.
    """
    if not os.path.exists(sdrf_path):
        raise FileNotFoundError(f"{sdrf_path} does not exist!")
    sdrf_df = pd.read_csv(sdrf_path, sep="\t", dtype=str)
    sdrf_df.columns = [col.lower() for col in sdrf_df.columns]
    return sdrf_df
