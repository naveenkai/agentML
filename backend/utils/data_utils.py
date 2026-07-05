"""DataFrame helpers for the upload response payload.

`get_column_info` and `get_preview` shape pandas data into JSON-safe
structures the frontend can render directly (used by api/routes/upload.py
and surfaced as the "data preview" table on the first message after
upload).
"""

import pandas as pd
import numpy as np


def get_column_info(df: pd.DataFrame) -> list[dict]:
    """Extract metadata for each column."""
    columns = []
    for col in df.columns:
        col_info = {
            "name": col,
            "dtype": str(df[col].dtype),
            "nunique": int(df[col].nunique()),
            "null_count": int(df[col].isnull().sum()),
            "null_pct": round(float(df[col].isnull().mean() * 100), 2),
            "sample_values": df[col].dropna().head(5).tolist(),
        }

        if pd.api.types.is_numeric_dtype(df[col]):
            col_info["mean"] = round(float(df[col].mean()), 4) if not df[col].isnull().all() else None
            col_info["median"] = round(float(df[col].median()), 4) if not df[col].isnull().all() else None
            col_info["std"] = round(float(df[col].std()), 4) if not df[col].isnull().all() else None
            col_info["min"] = float(df[col].min()) if not df[col].isnull().all() else None
            col_info["max"] = float(df[col].max()) if not df[col].isnull().all() else None

        columns.append(col_info)

    return columns


def get_preview(df: pd.DataFrame, n_rows: int = 20) -> list[dict]:
    """Get first n rows as list of dicts for JSON serialization."""
    preview_df = df.head(n_rows).copy()
    # Replace NaN with None for JSON serialization
    preview_df = preview_df.where(pd.notnull(preview_df), None)
    # Convert numpy types to Python types
    records = []
    for _, row in preview_df.iterrows():
        record = {}
        for col in preview_df.columns:
            val = row[col]
            if val is None or (isinstance(val, float) and np.isnan(val)):
                record[col] = None
            elif isinstance(val, (np.integer,)):
                record[col] = int(val)
            elif isinstance(val, (np.floating,)):
                record[col] = float(val)
            else:
                record[col] = val

        records.append(record)
    return records
