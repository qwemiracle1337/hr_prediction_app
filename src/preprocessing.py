from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.config import DATA_PROCESSED, DATA_RAW
from src.load_data import encode_attrition

logger = logging.getLogger(__name__)

DROP_COLUMNS = [
    "EmployeeCount",
    "EmployeeNumber",
    "Over18",
    "StandardHours",
    "DailyRate",
    "MonthlyRate",
    "StockOptionLevel",
    "PercentSalaryHike",
]


def drop_columns(X: pd.DataFrame) -> pd.DataFrame:
    present = [c for c in DROP_COLUMNS if c in X.columns]
    return X.drop(columns=present) if present else X.copy()


def fill_na(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    obj_cols = X.select_dtypes(include=["object", "category"]).columns
    X[obj_cols] = X[obj_cols].fillna("0")
    num_cols = X.select_dtypes(include=[np.number]).columns
    X[num_cols] = X[num_cols].fillna(X[num_cols].mean())
    return X


def to_bin(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    if "OverTime" in X.columns:
        X["OverTime"] = (X["OverTime"] == "Yes").astype(int)
    if "MaritalStatus" in X.columns:
        X["IsSingle"] = (X["MaritalStatus"] == "Single").astype(int)
    if "BusinessTravel" in X.columns:
        X["Travel_Rarely"] = (X["BusinessTravel"] == "Travel_Rarely").astype(int)
        X["Travel_Frequently"] = (X["BusinessTravel"] == "Travel_Frequently").astype(int)
    if "Gender" in X.columns:
        X["Male"] = (X["Gender"] == "Male").astype(int)
    X["tenure_ratio"] = X["YearsAtCompany"] / (X["TotalWorkingYears"] + 1e-5)
    X["satisfaction"] = (
        X["JobSatisfaction"] + X["EnvironmentSatisfaction"] + X["RelationshipSatisfaction"]
    ) / 3
    return X.drop(columns=["MaritalStatus", "BusinessTravel", "Gender"], errors="ignore")


def feature_engineering(X: pd.DataFrame) -> pd.DataFrame:
    return to_bin(fill_na(drop_columns(X)))


def preprocessing() -> Pipeline:
    return Pipeline(
        [
            ("drop_columns", FunctionTransformer(drop_columns)),
            ("fill_na", FunctionTransformer(fill_na)),
            ("to_bin", FunctionTransformer(to_bin)),
        ]
    )


def process_all_files(
    raw_folder: str = "raw", processed_folder: str = "processed"
) -> tuple[pd.DataFrame | None, pd.DataFrame | None, pd.DataFrame | None]:
    load_path = DATA_RAW.parent / raw_folder
    save_path = DATA_PROCESSED.parent / processed_folder
    save_path.mkdir(parents=True, exist_ok=True)

    files = [path for path in load_path.iterdir() if path.suffix == ".csv"]
    logger.info("csv files: %s", [path.name for path in files])

    pipeline = preprocessing()
    train_df = val_df = test_df = None

    for path in files:
        data = pd.read_csv(path)
        if "Attrition" in data.columns:
            data["Attrition"] = encode_attrition(data["Attrition"])

        name = path.name.lower()
        if "train" in name:
            train_df = pipeline.fit_transform(data)
            train_df.to_csv(save_path / "hr_train_processed.csv", index=False)
        elif "validation" in name or "_val" in name:
            val_df = pipeline.transform(data)
            val_df.to_csv(save_path / "hr_val_processed.csv", index=False)
        elif "test" in name:
            test_df = pipeline.transform(data)
            test_df.to_csv(save_path / "hr_test_processed.csv", index=False)

    return train_df, val_df, test_df
