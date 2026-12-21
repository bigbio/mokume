"""Read CSV identifiers without applying pandas' missing-value markers."""

from importlib import import_module


def read_identified_csv(source, id_columns=(0,), **options):
    """Read identifier columns verbatim and parse other values as usual."""
    pandas = import_module("pandas")
    # pandas can apply NA recognition after a string converter. Bytes preserve
    # the original text through parsing, including literal NA identifiers.
    frame = pandas.read_csv(
        source, converters=dict.fromkeys(id_columns, str.encode), **options
    )
    for identifier in id_columns:
        column = (
            frame.columns[identifier] if isinstance(identifier, int) else identifier
        )
        if column in frame.columns:
            frame[column] = frame[column].str.decode("utf-8")
    return frame
