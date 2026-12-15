import io
import zipfile
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
DATA_DIR = Path(__file__).parent.parent / "data" / "ml-latest-small"
REQUIRED_FILES = ("movies.csv", "ratings.csv")


def _use_os_certificates() -> None:
    try:
        import truststore

        truststore.inject_into_ssl()
    except ImportError:
        pass


def _download(data_dir: Path) -> None:
    _use_os_certificates()
    data_dir.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(URL, timeout=60) as response:
        zipfile.ZipFile(io.BytesIO(response.read())).extractall(data_dir.parent)


def load_data(data_dir: Path = DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    data_dir = Path(data_dir)
    if not all((data_dir / name).exists() for name in REQUIRED_FILES):
        _download(data_dir)

    movies = pd.read_csv(data_dir / "movies.csv")
    ratings = pd.read_csv(data_dir / "ratings.csv")

    movies["year"] = movies["title"].str.extract(r"\((\d{4})\)\s*$")[0].astype(float)
    movies["genres"] = [
        [] if g == "(no genres listed)" else g.split("|") for g in movies["genres"].fillna("")
    ]
    return movies, ratings


def split_by_user(ratings: pd.DataFrame, test_frac: float = 0.2, seed: int = 42
                  ) -> tuple[pd.DataFrame, pd.DataFrame]:
    shuffled = ratings.sample(frac=1, random_state=seed)
    position = shuffled.groupby("userId").cumcount()
    size = shuffled.groupby("userId")["movieId"].transform("size")
    is_test = position < (size * test_frac).round()
    return shuffled[~is_test].sort_index(), shuffled[is_test].sort_index()