import io
import zipfile
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
DATA_DIR = Path(__file__).parent / "data"
FOLDER = DATA_DIR / "ml-latest-small"
REQUIRED_FILES = ("movies.csv", "ratings.csv")


def _use_os_certificates():
    try:
        import truststore

        truststore.inject_into_ssl()
    except ImportError:
        pass


def _download():
    _use_os_certificates()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with urlopen(URL, timeout=60) as response:
        zipfile.ZipFile(io.BytesIO(response.read())).extractall(DATA_DIR)


def load():
    if not all((FOLDER / name).exists() for name in REQUIRED_FILES):
        _download()
    return pd.read_csv(FOLDER / "movies.csv"), pd.read_csv(FOLDER / "ratings.csv")