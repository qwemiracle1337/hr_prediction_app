from __future__ import annotations

import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib

from src.config import (
    ARTIFACTS_DIR,
    MIN_RECALL,
    PRODUCTION_METRICS_PATH,
    PRODUCTION_MODEL_PATH,
)

logger = logging.getLogger(__name__)


def _dump(path: Path, model: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def save_model(model: Any, name: str = "LogisticRegression") -> Path:
    path = ARTIFACTS_DIR / f"{name}.pkl"
    _dump(path, model)
    logger.info("saved %s", path)
    return path


def _production_recall() -> float | None:
    if not PRODUCTION_METRICS_PATH.exists():
        return None
    for line in PRODUCTION_METRICS_PATH.read_text().splitlines():
        if line.lower().startswith("recall"):
            return float(line.split(":")[-1].strip())
    return None


def quality_gate(metrics: dict[str, float]) -> tuple[bool, str]:
    recall = metrics["recall"]
    if recall < MIN_RECALL:
        return False, f"recall {recall:.4f} < {MIN_RECALL}"

    current = _production_recall()
    if current is not None and recall + 1e-6 < current:
        return False, f"recall {recall:.4f} < production {current:.4f}"
    return True, "ok"


def register_model(model: Any, metrics: dict[str, float], name: str = "LogisticRegression") -> bool:
    save_model(model, name=name)
    passed, reason = quality_gate(metrics)
    if not passed:
        logger.warning("rejected: %s", reason)
        (ARTIFACTS_DIR / "reject_reason.txt").write_text(reason)
        return False

    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    _dump(PRODUCTION_MODEL_PATH, model)
    _dump(ARTIFACTS_DIR / f"{name}_{ts}.pkl", model)
    PRODUCTION_METRICS_PATH.write_text(
        "\n".join(f"{key}: {value}" for key, value in metrics.items()) + f"\nversion: {ts}\n"
    )
    logger.info("promoted %s", PRODUCTION_MODEL_PATH)
    return True
