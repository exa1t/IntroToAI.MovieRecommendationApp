"""Per-user decision tree, final scoring, and explanations.

  train_tree  OWNER: Khánh     tree_score  OWNER: Huy
  score       OWNER: Khánh     explain     OWNER: Lộc

Idea: for one user, label each movie they rated as liked (rating >= 4) or not,
train a small DecisionTreeClassifier on the movie features, then rank unseen
movies by  alpha * P(like) + (1 - alpha) * popularity, after filters.
"""
from dataclasses import dataclass, field

import pandas as pd
from sklearn.tree import DecisionTreeClassifier

LIKE_THRESHOLD = 4.0


@dataclass
class Filters:
    genres: list[str] = field(default_factory=list)   # keep movies having ANY of these
    year_min: int | None = None
    year_max: int | None = None
    min_ratings: int = 0                               # drop obscure movies


def feature_columns(features: pd.DataFrame) -> list[str]:
    """Columns the tree trains on (everything in the feature table)."""
    return list(features.columns)


def train_tree(user_id: int, ratings: pd.DataFrame, features: pd.DataFrame,
               max_depth: int = 4, seed: int = 42) -> DecisionTreeClassifier:
    """Fit a tree on the movies `user_id` rated (X = features, y = rating >= 4).
    Edge case: if the user has only one class, still return something usable
    (e.g. DummyClassifier-like behaviour) so score() never crashes."""
    raise NotImplementedError("TODO(Khánh)")


def tree_score(tree: DecisionTreeClassifier, features: pd.DataFrame) -> pd.Series:
    """P(like) for every movie in `features`, indexed by movieId, in [0, 1].
    Careful: predict_proba column order follows tree.classes_."""
    raise NotImplementedError("TODO(Huy)")


def score(user_id: int, ratings: pd.DataFrame, features: pd.DataFrame,
          popularity: pd.Series, filters: Filters | None = None,
          alpha: float = 0.7, k: int = 10) -> pd.DataFrame:
    """Top-k recommendations for `user_id`.
    Steps: train_tree -> tree_score -> mix with popularity -> drop movies the
    user already rated -> apply filters -> sort desc -> head(k).
    Returns DataFrame indexed by movieId with columns
        tree, popularity, final
    """
    raise NotImplementedError("TODO(Khánh)")


def explain(tree: DecisionTreeClassifier, features: pd.DataFrame, movie_id: int) -> str:
    names = feature_columns(features)
    nodes = tree.decision_path(features.loc[[movie_id], names]).indices
    t = tree.tree_
    lower, upper = {}, {}
    for node, child in zip(nodes[:-1], nodes[1:]):
        name, cut = names[t.feature[node]], float(t.threshold[node])
        if child == t.children_left[node]:
            upper[name] = min(cut, upper.get(name, cut))
        else:
            lower[name] = max(cut, lower.get(name, cut))

    reasons = []
    for name in dict.fromkeys(names[t.feature[node]] for node in nodes[:-1]):
        if name.startswith("genre_"):
            reasons.append(f"{name} = {int(name in lower)}")
            continue
        for sign, bounds in ((">", lower), ("<=", upper)):
            if name in bounds:
                cut = bounds[name]
                text = f"{cut:.2f}" if name == "avg_rating" else str(int(cut))
                reasons.append(f"{name} {sign} {text}")

    if not reasons:
        return "Recommended because: it is popular (your ratings show no clear pattern yet)"
    return "Recommended because: " + ", ".join(reasons)