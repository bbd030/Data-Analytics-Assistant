"""Read the same CSV in both the workbench and standalone classifier."""
import pandas as pd


class TableFormatError(ValueError):
    """A safe, user-facing explanation without any table content."""


def check_header(header):
    # The default pandas parser silently renames duplicates to name.1, name.2, ...
    if not header.empty:
        names = [str(name) for name in header.iloc[0] if pd.notna(name) and name != ""]
        if len(set(names)) != len(names):
            raise TableFormatError("字段名称重复，请调整表头后重试。")


def read_csv(source, encoding="utf-8-sig"):
    options = dict(encoding=encoding, keep_default_na=False, low_memory=False)
    # Include the first record so an extra field cannot become an implicit index.
    try:
        check_header(pd.read_csv(source, header=None, nrows=2, dtype=str, **options))
    except pd.errors.ParserError:
        raise TableFormatError("请检查 CSV 的列数、引号和分隔符。") from None
    if hasattr(source, "seek"):
        source.seek(0)
    return pd.read_csv(source, na_values=[""], **options)
