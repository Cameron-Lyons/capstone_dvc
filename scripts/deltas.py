"""Year-over-year census feature helpers shared by prep and modeling scripts."""


def delta_column_name(source_col: str) -> str:
    """Build a delta column name from the real 2020 column, not a loop variable name."""
    return f"delta_{source_col}"


def add_year_deltas(df, cols_2020, cols_2019):
    """Add delta_<col2020> = col2020 - col2019 for each paired census column.

    Mutates and returns ``df``. Pair lengths must match.
    """
    if len(cols_2020) != len(cols_2019):
        raise ValueError(
            "cols_2020 and cols_2019 must be the same length; "
            f"got {len(cols_2020)} and {len(cols_2019)}"
        )
    for col2020, col2019 in zip(cols_2020, cols_2019):
        df[delta_column_name(col2020)] = df[col2020] - df[col2019]
    return df
