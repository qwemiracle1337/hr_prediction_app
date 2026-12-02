from __future__ import annotations

import logging
import os
import sys

import mlflow
import pandas as pd
from dotenv import load_dotenv

from src.config import DATA_RAW, MLFLOW_EXPERIMENT, MLFLOW_URI, setup_logging
from src.load_data import encode_attrition
from src.ml_model import train_model
from src.predict import predict
from src.save_model import register_model

logger = logging.getLogger(__name__)


def setup_mlflow() -> None:
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)


def load_splits() -> tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(DATA_RAW / "raw_eda_hr_train.csv")
    test = pd.read_csv(DATA_RAW / "raw_eda_hr_test.csv")
    train["Attrition"] = encode_attrition(train["Attrition"])
    test["Attrition"] = encode_attrition(test["Attrition"])
    logger.info(
        "positives train=%s test=%s",
        int(train["Attrition"].sum()),
        int(test["Attrition"].sum()),
    )
    return train, test


def main() -> int:
    load_dotenv()
    setup_logging()
    setup_mlflow()

    model_name = os.getenv("MODEL_NAME", "LogisticRegression")
    logger.info("model=%s", model_name)

    train, test = load_splits()
    model = train_model(train)
    metrics = predict(model, test)
    if not register_model(model, metrics, name=model_name):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
