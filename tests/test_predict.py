from src.config import ARTIFACTS_DIR


def test_artifacts_exist():
    for name in ("recall_score.txt", "classification_report.txt"):
        path = ARTIFACTS_DIR / name
        assert path.exists()
        assert path.stat().st_size > 0
