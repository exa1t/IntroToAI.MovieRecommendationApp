"""Loading and splitting the MovieLens data.   OWNER: Huy

Contract (everyone else depends on these column names — don't rename them):
  movies  : movieId (int), title (str), genres (list[str]), year (int or NaN)
  ratings : userId (int), movieId (int), rating (float 0.5–5.0), timestamp (int)
"""
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).parent / "data" / "ml-latest-small"


def load_data(data_dir: Path = DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (movies, ratings) following the contract above.

    - split `genres` "Action|Comedy" -> ["Action", "Comedy"]; "(no genres listed)" -> []
    - pull the year out of the title, e.g. "Toy Story (1995)" -> 1995
    """
    raise NotImplementedError("TODO(Huy)")


def split_by_user(ratings: pd.DataFrame, test_frac: float = 0.2, seed: int = 42
                  ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per user, hold out `test_frac` of their ratings as test. Returns (train, test).
    Use the same seed everywhere so results are reproducible."""
    raise NotImplementedError("TODO(Huy)")
