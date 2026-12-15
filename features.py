"""Movie feature table and popularity.   OWNER: Lộc

Contract:
  build_features -> DataFrame indexed by movieId with columns
      genre_<Name> (0/1, one per genre), year, avg_rating, n_ratings
  popularity_score -> Series indexed by movieId, values in [0, 1]
"""
import pandas as pd


def build_features(movies: pd.DataFrame, ratings: pd.DataFrame) -> pd.DataFrame:
    movies = movies.set_index("movieId")
    all_genres = sorted({g for genres in movies["genres"] for g in genres})
    features = pd.DataFrame(
        {f"genre_{g}": [int(g in genres) for genres in movies["genres"]] for g in all_genres},
        index=movies.index,
    )
    features["year"] = movies["year"].fillna(movies["year"].median()).astype(int)

    stats = ratings.groupby("movieId")["rating"].agg(["mean", "count"])
    features["avg_rating"] = stats["mean"].reindex(features.index).fillna(stats["mean"].mean())
    features["n_ratings"] = stats["count"].reindex(features.index).fillna(0).astype(int)
    return features


def popularity_score(features: pd.DataFrame, m: int = 20) -> pd.Series:
    v = features["n_ratings"]
    r = features["avg_rating"]
    c = r.mean()
    wr = v / (v + m) * r + m / (v + m) * c
    spread = wr.max() - wr.min()
    if spread == 0:
        return pd.Series(0.0, index=features.index, name="popularity")
    return ((wr - wr.min()) / spread).rename("popularity")