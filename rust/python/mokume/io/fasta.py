"""
FASTA file handling utilities.
"""

import logging
from collections import defaultdict
from typing import Dict, List, Set, Tuple

import pyopenms

from mokume.core.constants import get_accession

AASequence = getattr(pyopenms, "AASequence")
FASTAFile = getattr(pyopenms, "FASTAFile")
ProteaseDigestion = getattr(pyopenms, "ProteaseDigestion")

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


def load_fasta(fasta_path: str) -> List:
    """
    Load a FASTA file and return the list of protein entries.

    Parameters
    ----------
    fasta_path : str
        Path to the FASTA file.

    Returns
    -------
    List
        List of FASTA protein entries.
    """
    fasta_proteins = []
    FASTAFile().load(fasta_path, fasta_proteins)
    return fasta_proteins


_NONSTANDARD_AA = {"X", "B", "Z", "J", "U", "O"}


def _strip_nonstandard_aa(sequence: str) -> str:
    """Remove non-standard amino acids from a protein sequence."""
    for aa in _NONSTANDARD_AA:
        sequence = sequence.replace(aa, "")
    return sequence


def canonicalize_isoform(accession: str) -> str:
    """Strip UniProt isoform suffix to obtain the canonical accession.

    UniProt convention encodes alternative splice isoforms as
    ``<primary_accession>-<isoform_number>`` (e.g. ``P05067-2``). The
    canonical entry shares its sequence with ``<primary_accession>-1`` and
    is also exported simply as ``<primary_accession>``. Non-canonical
    isoforms often share most of their peptides with the canonical entry,
    which makes them indistinguishable in shotgun proteomics. Collapsing
    isoforms to the canonical accession is the conventional UniProt
    accession behaviour and matches the gpGrouper protein grouping
    contract (Saltzman et al. 2018 MCP 17:2270).

    Plain accessions without a numeric suffix and accessions whose suffix
    is not purely numeric (e.g. ``P02768ups``) are returned unchanged.

    Parameters
    ----------
    accession : str
        Protein accession in any UniProt-compatible form.

    Returns
    -------
    str
        Canonical accession (suffix stripped) or ``accession`` if no
        UniProt-style isoform suffix is present.
    """
    if "-" not in accession:
        return accession
    base, suffix = accession.rsplit("-", 1)
    if not base or not suffix.isdigit():
        return accession
    return base


def canonicalize_isoforms_map(
    accession_to_peptides: Dict[str, Set[str]],
) -> Tuple[Dict[str, Set[str]], Dict[str, str]]:
    """Collapse a per-accession peptide map onto canonical accessions.

    For every accession the peptide set is unioned onto the canonical
    accession produced by :func:`canonicalize_isoform`. The second return
    value records the alias mapping so callers can rewrite downstream
    tables (e.g. peptide-protein rows) without re-running digestion.

    Parameters
    ----------
    accession_to_peptides : dict[str, set[str]]
        Mapping from accession to its digested peptide set.

    Returns
    -------
    tuple
        ``(canonical_to_peptides, original_to_canonical)``.
    """
    canonical_to_peptides: Dict[str, Set[str]] = {}
    original_to_canonical: Dict[str, str] = {}
    for accession, peps in accession_to_peptides.items():
        canonical = canonicalize_isoform(accession)
        original_to_canonical[accession] = canonical
        if canonical in canonical_to_peptides:
            canonical_to_peptides[canonical].update(peps)
        else:
            canonical_to_peptides[canonical] = set(peps)
    return canonical_to_peptides, original_to_canonical


def _digest_one(sequence, digestor: ProteaseDigestion, min_aa: int, max_aa: int):
    """Digest a single sequence and return its peptide set.

    Uses ``pep.toString()`` rather than ``str(pep)`` to keep peptide string
    keys stable across pyOpenMS versions (``__str__`` has varied; ``toString``
    is part of the documented API).
    """
    digest: List = []
    digestor.digest(sequence, digest, min_aa, max_aa)
    return {pep.toString() for pep in digest}


def digest_fasta_full(
    fasta: str,
    enzyme: str,
    min_aa: int,
    max_aa: int,
    *,
    canonicalize_isoforms: bool = True,
    compute_mw: bool = False,
    missed_cleavages: int = 0,
) -> Tuple[Dict[str, Set[str]], Dict[str, Set[str]], Dict[str, float]]:
    """Digest every protein in a FASTA and return the full peptide indices.

    Parameters
    ----------
    fasta : str
        Path to the FASTA file containing protein sequences.
    enzyme : str
        Name of the enzyme used for protein digestion (e.g. ``Trypsin``).
    min_aa : int
        Minimum number of amino acids for peptides to be retained.
    max_aa : int
        Maximum number of amino acids for peptides to be retained.
    canonicalize_isoforms : bool, optional
        When ``True`` (default), UniProt isoform suffixes (``-2``, ``-3``,
        ...) are stripped and peptide sets are unioned onto the canonical
        accession via :func:`canonicalize_isoforms_map`. Set to ``False``
        to preserve every original FASTA accession verbatim.
    compute_mw : bool, optional
        When ``True``, the third return value is populated with per-accession
        monoisotopic molecular weights. Defaults to ``False`` to save the
        digest cost when MW is not needed.
    missed_cleavages : int, optional
        Maximum missed cleavages in the theoretical digest (default ``0``).

    Returns
    -------
    tuple
        ``(accession_to_peptides, peptide_to_accessions, accession_to_mw)``
        where every accession is canonical when ``canonicalize_isoforms`` is
        ``True``. ``accession_to_mw`` is empty when ``compute_mw`` is
        ``False``.
    """
    fasta_proteins = load_fasta(fasta)
    digestor = ProteaseDigestion()
    digestor.setEnzyme(enzyme)
    digestor.setMissedCleavages(missed_cleavages)

    accession_to_peptides: Dict[str, Set[str]] = {}
    accession_to_mw: Dict[str, float] = {}
    for entry in fasta_proteins:
        accession = get_accession(entry.identifier)
        try:
            aa_sequence = AASequence.fromString(_strip_nonstandard_aa(entry.sequence))
            peptides = _digest_one(aa_sequence, digestor, min_aa, max_aa)
        except (ValueError, RuntimeError) as exc:
            logger.warning("Skipping %s: %s", accession, exc)
            continue
        if accession in accession_to_peptides:
            accession_to_peptides[accession].update(peptides)
        else:
            accession_to_peptides[accession] = peptides
        if compute_mw and accession not in accession_to_mw:
            try:
                accession_to_mw[accession] = aa_sequence.getMonoWeight()
            except (ValueError, RuntimeError) as exc:
                logger.warning("Skipping MW for %s: %s", accession, exc)

    if canonicalize_isoforms:
        accession_to_peptides, alias_map = canonicalize_isoforms_map(
            accession_to_peptides
        )
        if compute_mw and accession_to_mw:
            canonical_mw: Dict[str, float] = {}
            for original, mw in accession_to_mw.items():
                # Keep the first MW observed per canonical (canonical entry's
                # own MW takes priority when present, since iteration order
                # preserves the FASTA order).
                canonical_mw.setdefault(alias_map.get(original, original), mw)
            accession_to_mw = canonical_mw

    peptide_to_accessions: dict[str, set[str]] = defaultdict(set)
    for accession, peptides in accession_to_peptides.items():
        for peptide in peptides:
            peptide_to_accessions[peptide].add(accession)
    logger.info(
        "Digested %d %saccessions into %d distinct peptides",
        len(accession_to_peptides),
        "canonical " if canonicalize_isoforms else "",
        len(peptide_to_accessions),
    )
    return accession_to_peptides, peptide_to_accessions, accession_to_mw
