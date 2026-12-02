from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import DATA_RAW


def encode_attrition(series: pd.Series) -> pd.Series:
    if series.dtype == object or pd.api.types.is_string_dtype(series):
        mapped = series.map({"Yes": 1, "No": 0})
        if mapped.notna().all():
            return mapped.astype(int)
    return series.astype(int)


class DataLoader:
    def __init__(self, raw_data_path: Path | None = None) -> None:
        self.raw_data_path = raw_data_path or DATA_RAW / "hr_data.csv"

    def load_data(self) -> pd.DataFrame:
        if not self.raw_data_path.exists():
            raise FileNotFoundError(self.raw_data_path)
        df = pd.read_csv(self.raw_data_path)
        if "Attrition" in df.columns:
            df["Attrition"] = encode_attrition(df["Attrition"])
        return df


def load_data(raw_folder: str = "raw") -> pd.DataFrame:
    return DataLoader(DATA_RAW.parent / raw_folder / "hr_data.csv").load_data()
