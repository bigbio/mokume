"""QPX intensity SQL shared by TissueMap loaders."""


def measured_intensity_clause(columns, entry="unnest"):
    """Keep measured labels, treating an absent or null imputed list as empty."""
    if "imputed_labels" not in columns:
        return "TRUE"
    return f"NOT COALESCE(list_contains(imputed_labels, {entry}.label), FALSE)"
