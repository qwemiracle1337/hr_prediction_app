import joblib

from src.config import ARTIFACTS_DIR
from src.save_model import quality_gate


def test_model_pkl_exists():
    pkl_files = list(ARTIFACTS_DIR.glob("*.pkl"))
    assert pkl_files
    for path in pkl_files:
        model = joblib.load(path)
        assert hasattr(model, "predict")


def test_quality_gate_rejects_low_recall():
    ok, reason = quality_gate({"recall": 0.1})
    assert not ok
    assert "recall" in reason
