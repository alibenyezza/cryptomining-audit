import pytest

from cryptoaudit.data import load_dataset
from cryptoaudit.evaluate import tuning_validation_split


@pytest.fixture(scope="session")
def small():
    """Real data, small: 30k deduplicated flows of the design file, split Dec-Jan / Feb."""
    df, _ = load_dataset(n_rows=30_000)
    return tuning_validation_split(df)
