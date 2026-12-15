"""Movie feature table and popularity.   OWNER: Lộc

Contract:
  build_features -> DataFrame indexed by movieId with columns
      genre_<Name> (0/1, one per genre), year, avg_rating, n_ratings
  popularity_score -> Series indexed by movieId, values in [0, 1]
"""
import pandas as pd


def build_features(movies: pd.DataFrame, ratings: pd.DataFrame) -> pd.DataFrame:
    """One row per movie. Compute avg_rating / n_ratings from `ratings`
    (pass the TRAIN split, never test). Fill a missing year with the median."""
    raise NotImplementedError("TODO(Lộc)")


def popularity_score(features: pd.DataFrame, m: int = 20) -> pd.Series:
    """Bayesian (IMDb-style) weighted rating, scaled to [0, 1]:
        WR = v/(v+m) * R + m/(v+m) * C
    v = n_ratings, R = avg_rating, C = mean rating over all movies.
    Then min-max scale so it can be mixed with tree_score."""
    raise NotImplementedError("TODO(Lộc)")
