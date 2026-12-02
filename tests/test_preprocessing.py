import pandas as pd

from src.config import DATA_PROCESSED


def test_processed_files_have_no_nan():
    assert DATA_PROCESSED.exists()
    csv_files = list(DATA_PROCESSED.glob("*.csv"))
    assert csv_files
    for path in csv_files:
        df = pd.read_csv(path)
        assert df.isnull().sum().sum() == 0, path.name
