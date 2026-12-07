"""Binding-level tests: the compiled extension loads and the CLI entry behaves."""

import csv
import importlib
import sys
from pathlib import Path

import pandas as pd
import pytest
import pyopenms

import mokume
from mokume.__main__ import main as console_main
from mokume._pibaq_digest import build_pibaq_digest
from mokume.quantification.pibaq import (
    peptides_to_protein as compatibility_peptides_to_protein,
)

ProteaseDB = getattr(pyopenms, "ProteaseDB")
run_cli = getattr(importlib.import_module("mokume._mokume"), "run_cli")
FEATURE_PARQUET = Path(__file__).parent / "example" / "feature_wide.parquet"
PIBAQ_FIXTURES = Path(__file__).parent / "fixtures" / "pibaq"
RUNTIME_REFERENCE = pd.read_csv(
    PIBAQ_FIXTURES / "runtime_catalog.tsv", sep="\t", float_precision="round_trip"
)
RUNTIME_PROTEASES = {entry["name"] for entry in mokume.protease_catalog()}


def _pyopenms_text(value):
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def test_version_is_nonempty():
    assert mokume.version()
    assert mokume.__version__ == mokume.version()


def test_pibaq_compatibility_wrapper_dispatches_native(monkeypatch, tmp_path):
    """The legacy Python call shape maps losslessly onto the native command."""
    captured = {}
    monkeypatch.setattr(
        mokume, "peptides2protein", lambda **kwargs: captured.update(kwargs)
    )

    compatibility_peptides_to_protein(
        "proteome.fasta",
        "peptides.csv",
        "Trypsin",
        False,
        7,
        30,
        False,
        False,
        0,
        0.0,
        "",
        str(tmp_path / "proteins.tsv"),
        False,
        str(tmp_path / "qc.pdf"),
        families_yaml="families.yaml",
        min_shared=2,
        min_anchors=1,
        high_anchor_threshold=3,
    )

    assert captured == {
        "quant_method": "pibaq",
        "fasta": "proteome.fasta",
        "peptides": "peptides.csv",
        "enzyme": "Trypsin",
        "normalize": False,
        "min_aa": 7,
        "max_aa": 30,
        "tpa": False,
        "ruler": False,
        "ploidy": None,
        "cpc": None,
        "organism": None,
        "output": str(tmp_path / "proteins.tsv"),
        "min_shared": 2,
        "min_anchors": 1,
        "high_anchor_threshold": 3,
        "families": "families.yaml",
    }


@pytest.mark.parametrize(
    ("ploidy", "cpc", "organism"), [(0, 0.0, ""), (2, 200.0, "human")]
)
def test_pibaq_compatibility_runs_without_ruler(tmp_path, ploidy, cpc, organism):
    """Legacy ruler placeholders without --ruler run the native piBAQ command."""
    fasta, peptide_table = _runtime_catalog_case(tmp_path, "Trypsin")
    native = tmp_path / "native.tsv"
    compatibility = tmp_path / "compatibility.tsv"
    mokume.peptides2protein(
        quant_method="pibaq",
        peptides=str(peptide_table),
        fasta=str(fasta),
        enzyme="Trypsin",
        min_aa=1,
        max_aa=1000,
        output=str(native),
    )
    compatibility_peptides_to_protein(
        str(fasta),
        str(peptide_table),
        "Trypsin",
        False,
        1,
        1000,
        False,
        False,
        ploidy,
        cpc,
        organism,
        str(compatibility),
        False,
        str(tmp_path / "qc.pdf"),
    )
    _assert_pibaq_equal(
        pd.read_csv(compatibility, sep="\t"), pd.read_csv(native, sep="\t")
    )


def test_compute_wrapper_rejects_bad_method(tmp_path):
    # A bad --quant-method value is rejected by clap inside the extension and surfaced
    # as a normal RuntimeError -- no interpreter teardown.
    with pytest.raises(RuntimeError):
        mokume.peptides2protein(
            quant_method="definitely-not-a-method",
            peptides="/nonexistent/peptides.csv",
            output=str(tmp_path / "out.tsv"),
        )


def test_run_cli_help_exits_zero():
    assert run_cli(["--help"]) == 0


def test_run_cli_subcommand_help_exits_zero():
    assert run_cli(["quantify", "features2proteins", "--help"]) == 0


def test_run_cli_unknown_subcommand_is_nonzero():
    assert run_cli(["definitely-not-a-subcommand"]) != 0


def test_runtime_protease_catalog_matches_installed_pyopenms():
    database = ProteaseDB()
    names = []
    database.getAllNames(names)
    expected = []
    for raw_name in names:
        enzyme = database.getEnzyme(raw_name)
        expected.append(
            {
                "name": _pyopenms_text(enzyme.getName()),
                "regex": _pyopenms_text(enzyme.getRegEx()),
                "synonyms": sorted(
                    _pyopenms_text(value) for value in enzyme.getSynonyms()
                ),
            }
        )
    catalog = mokume.protease_catalog()

    assert catalog == sorted(expected, key=lambda entry: entry["name"])


def test_runtime_provider_digests_every_installed_protease(tmp_path):
    fasta = tmp_path / "catalog.fasta"
    fasta.write_text(
        ">P1\nAKPRAKRDDEFLP\n>P2\nAKPRAKRDDEYLP\n",
        encoding="utf-8",
    )
    catalog_hashes = set()
    for entry in mokume.protease_catalog():
        mapping, provenance = build_pibaq_digest(
            (str(fasta), entry["name"], 1, 1000, 0)
        )
        assert mapping["P1"]
        assert mapping["P2"]
        assert provenance["enzyme"] == entry["name"]
        assert provenance["min_aa"] == 1
        assert provenance["max_aa"] == 1000
        assert provenance["missed_cleavages"] == 0
        assert len(provenance["catalog_hash"]) == 64
        catalog_hashes.add(provenance["catalog_hash"])
        for synonym in entry["synonyms"]:
            synonym_mapping, synonym_provenance = build_pibaq_digest(
                (str(fasta), synonym, 1, 1000, 0)
            )
            assert synonym_mapping == mapping
            assert synonym_provenance["enzyme"] == entry["name"]

    assert len(catalog_hashes) == 1


def test_runtime_digest_preserves_fasta_accession_contract(tmp_path):
    fasta = tmp_path / "accessions.fasta"
    fasta.write_text(
        ">sp|P12345-2|PROT_ISOFORM\nAAAA\n"
        ">tr|P12345|PROT_CANONICAL\nCCCC\n"
        ">P02768ups|ALBU_HUMAN_UPS\nDDDD\n"
        ">O13547\nEEEE\n",
        encoding="utf-8",
    )

    mapping, _ = build_pibaq_digest((str(fasta), "no cleavage", 1, 100, 0))

    assert mapping == {
        "P12345": {"AAAA", "CCCC"},
        "P02768ups": {"DDDD"},
        "O13547": {"EEEE"},
    }


def _runtime_catalog_case(tmp_path, enzyme):
    """Build a two-sample table from one runtime pyOpenMS digest."""
    fasta = tmp_path / "proteome.fasta"
    fasta.write_text(
        ">sp|P10001|ALPHA\nAKPRAKRDDEFLPMSTY\n"
        ">tr|P10002|BETA\nAKPRAKRDDEYLPQSTY\n"
        ">P10003\nMNGHIVCKTELA\n",
        encoding="utf-8",
    )
    mapping, _ = build_pibaq_digest((str(fasta), enzyme, 1, 1000, 0))
    peptide_owners = {}
    for protein in sorted(mapping):
        for peptide in sorted(mapping[protein]):
            peptide_owners.setdefault(peptide, protein)
    observations = []
    for index, peptide in enumerate(sorted(peptide_owners), start=1):
        protein = peptide_owners[peptide]
        observations.extend(
            [
                (protein, peptide, "S1", "A", 100.0 + index),
                (protein, peptide, "S2", "B", 250.0 + 2 * index),
            ]
        )
    peptide_table = tmp_path / "peptides.csv"
    pd.DataFrame(
        observations,
        columns=[
            "ProteinName",
            "PeptideCanonical",
            "SampleID",
            "Condition",
            "NormIntensity",
        ],
    ).to_csv(peptide_table, index=False)
    return fasta, peptide_table


def _assert_pibaq_equal(actual, expected, extra_sort=()):
    """Compare public piBAQ columns after deterministic row sorting."""
    columns = list(expected.columns)
    sort_by = ["ProteinName", "SampleID", "Condition", *extra_sort]
    actual = actual.sort_values(sort_by).reset_index(drop=True)
    expected = expected.sort_values(sort_by).reset_index(drop=True)
    pd.testing.assert_frame_equal(
        actual[columns],
        expected[columns],
        check_dtype=False,
        check_exact=False,
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.parametrize(
    "enzyme",
    sorted(RUNTIME_PROTEASES.intersection(RUNTIME_REFERENCE["enzyme"])),
)
def test_rust_pibaq_matches_frozen_reference_for_runtime_catalog(tmp_path, enzyme):
    fasta, peptide_table = _runtime_catalog_case(tmp_path, enzyme)
    rust_output = tmp_path / "rust.tsv"
    expected = RUNTIME_REFERENCE.loc[RUNTIME_REFERENCE["enzyme"].eq(enzyme)].drop(
        columns="enzyme"
    )
    mokume.peptides2protein(
        quant_method="pibaq",
        peptides=str(peptide_table),
        fasta=str(fasta),
        enzyme=enzyme,
        min_aa=1,
        max_aa=1000,
        min_shared=2,
        min_anchors=1,
        high_anchor_threshold=3,
        output=str(rust_output),
    )
    _assert_pibaq_equal(pd.read_csv(rust_output, sep="\t"), expected)


def test_rust_pibaq_matches_frozen_allocation_with_tpa_by_fraction(tmp_path):
    # Encode each fraction as its own sample on the native command path.
    fasta = tmp_path / "proteome.fasta"
    fasta.write_text(">A\nAAAAAAAKDDDDDDDK\n>B\nCCCCCCCKDDDDDDDK\n", encoding="utf-8")
    peptides = tmp_path / "peptides.csv"
    peptides.write_text(
        "ProteinName,PeptideCanonical,SampleID,Condition,NormIntensity\n"
        "A,AAAAAAAK,F1,C1,100\n"
        "B,CCCCCCCK,F1,C1,300\n"
        "A,DDDDDDDK,F1,C1,400\n"
        "A,AAAAAAAK,F2,C1,200\n"
        "B,CCCCCCCK,F2,C1,200\n"
        "B,DDDDDDDK,F2,C1,600\n",
        encoding="utf-8",
    )
    output = tmp_path / "pibaq.tsv"
    mokume.peptides2protein(
        quant_method="pibaq",
        peptides=peptides,
        fasta=fasta,
        enzyme="Trypsin",
        min_aa=1,
        min_shared=1,
        tpa=True,
        output=output,
    )

    actual = pd.read_csv(output, sep="\t").rename(columns={"SampleID": "Fraction"})
    actual["SampleID"] = "S1"
    expected = pd.read_csv(PIBAQ_FIXTURES / "tpa_extra_groups.tsv", sep="\t")
    # Use the masses of the FASTA sequences in place of the injected weights.
    sequence_type = getattr(pyopenms, "AASequence")
    molecular_weights = {
        "A": sequence_type.fromString("AAAAAAAKDDDDDDDK").getMonoWeight(),
        "B": sequence_type.fromString("CCCCCCCKDDDDDDDK").getMonoWeight(),
    }
    expected["MolecularWeight"] = expected["ProteinName"].map(molecular_weights)
    expected["TPA"] = expected["NormIntensity"] / expected["MolecularWeight"]
    _assert_pibaq_equal(actual, expected, extra_sort=("Fraction",))


def test_rust_pibaq_ruler_uses_histone_intensity_per_condition(tmp_path):
    fasta = tmp_path / "proteome.fasta"
    fasta.write_text(
        ">H2AW_HUMAN\nAAAAAAAK\n>P1\nCCCCCCCK\n>H2AJ_HUMAN\nDDDDDDDK\n>P2\nEEEEEEEK\n",
        encoding="utf-8",
    )
    peptides = tmp_path / "peptides.csv"
    peptides.write_text(
        "ProteinName,PeptideCanonical,SampleID,Condition,NormIntensity\n"
        "H2AW_HUMAN,AAAAAAAK,S1,C1,20\n"
        "P1,CCCCCCCK,S3,C1,5\n"
        "H2AJ_HUMAN,DDDDDDDK,S2,C2,30\n"
        "P2,EEEEEEEK,S4,C2,10\n",
        encoding="utf-8",
    )
    output = tmp_path / "ruler.tsv"
    mokume.peptides2protein(
        quant_method="pibaq",
        peptides=peptides,
        fasta=fasta,
        enzyme="Trypsin",
        tpa=True,
        ruler=True,
        organism="human",
        ploidy=2,
        cpc=1,
        output=output,
    )

    proteins = pd.read_csv(output, sep="\t").set_index("ProteinName")
    diploid_dna_mass = 2 * 3.22e9 * 617.96  # Da
    ratios = proteins["CopyNumber"] * proteins["MolecularWeight"] / diploid_dna_mass
    assert ratios.to_dict() == pytest.approx(
        {"H2AW_HUMAN": 1.0, "P1": 0.25, "H2AJ_HUMAN": 1.0, "P2": 1 / 3}
    )


def test_features2proteins_pibaq_uses_runtime_digest(tmp_path):
    fasta = tmp_path / "proteome.fasta"
    fasta.write_text(
        ">sp|Q86U42|PABP2_HUMAN\nAAAAAAAAAAGAAGGR\n",
        encoding="utf-8",
    )
    output = tmp_path / "proteins.csv"

    mokume.features2proteins(
        parquet=str(FEATURE_PARQUET),
        output=str(output),
        quant_method="pibaq",
        fasta=str(fasta),
        pibaq_enzyme="no cleavage",
        min_aa=1,
        pibaq_max_aa=1000,
        run_normalization="none",
        sample_normalization="none",
    )

    with output.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["ProteinName"] == "Q86U42"


def test_console_pibaq_uses_runtime_digest(tmp_path, monkeypatch):
    fasta = tmp_path / "proteome.fasta"
    fasta.write_text(">P1\nAKPRAKRDDEFLP\n", encoding="utf-8")
    peptide_table = tmp_path / "peptides.csv"
    peptide_table.write_text(
        "ProteinName,PeptideCanonical,SampleID,Condition,NormIntensity\n"
        "P1,AKPRAKRDDEFLP,S1,A,100.0\n",
        encoding="utf-8",
    )
    output = tmp_path / "proteins.tsv"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mokume",
            "quantify",
            "peptides2protein",
            "--quant-method",
            "pibaq",
            "--peptides",
            str(peptide_table),
            "--fasta",
            str(fasta),
            "--enzyme",
            "no cleavage",
            "--min-aa",
            "1",
            "--max-aa",
            "1000",
            "--output",
            str(output),
        ],
    )

    with pytest.raises(SystemExit) as exit_info:
        console_main()

    assert exit_info.value.code == 0
    with output.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    assert len(rows) == 1
    assert rows[0]["ProteinName"] == "P1"
    assert float(rows[0]["PiBAQ"]) > 0


def test_matrix_level_compute_api():
    matrix = [
        [2.0, 4.0, 8.0, 32.0, 64.0, 128.0],
        [8.0, 16.0, 32.0, 8.0, 16.0, 32.0],
        [32.0, None, 128.0, 4.0, 8.0, 16.0],
    ]
    normalized = mokume.normalize_matrix(
        matrix,
        "median",
        ["a1", "a2", "a3", "b1", "b2", "b3"],
        2,
    )
    assert len(normalized) == len(matrix)
    assert all(len(row) == 6 for row in normalized)

    imputed = mokume.impute_matrix(normalized, "mean", threads=2)
    assert imputed[2][1] is not None

    results = mokume.differential_expression(
        ["P1", "P2", "P3"],
        imputed,
        3,
        3,
        "limma",
        condition_a="case",
        condition_b="control",
        threads=2,
    )
    assert results
    assert {"ProteinName", "log2FC", "pvalue", "adj_pvalue", "significance"} <= set(
        results[0]
    )


def test_matrix_deqms_validates_peptide_count_contract():
    """Reject missing or invalid DEqMS counts and duplicate protein IDs."""
    matrix = [
        [2.0, 4.0, 8.0, 32.0, 64.0, 128.0],
        [8.0, 16.0, 32.0, 8.0, 16.0, 32.0],
    ]

    with pytest.raises(RuntimeError, match="peptide_counts are required"):
        mokume.differential_expression(["P1", "P2"], matrix, 3, 3, "deqms")

    with pytest.raises(RuntimeError, match="finite positive integers"):
        mokume.differential_expression(
            ["P1", "P2"],
            matrix,
            3,
            3,
            "deqms",
            peptide_counts=[1, 0],
        )

    with pytest.raises(RuntimeError, match="must be unique"):
        mokume.differential_expression(["P1", " P1 "], matrix, 3, 3, "limma")
