import numpy as np
import pandas as pd

from data import load_data
from features import build_features, popularity_score
from model import LIKE_THRESHOLD, train_tree, tree_score

K = 10
GIVEN = (10, 20, 40)
MIN_TEST = 20
N_USERS = 100
ALPHA = 0.7
SEED = 0


def precision_recall_at_k(recommended: list[int], relevant: set[int], k: int = K
                          ) -> tuple[float, float]:
    hits = len(set(recommended[:k]) & relevant)
    recall = hits / len(relevant) if relevant else 0.0
    return hits / k, recall


def rank(scores: pd.Series, tiebreak: pd.Series, k: int = K) -> list[int]:
    table = pd.DataFrame({"s": scores, "t": tiebreak})
    return table.sort_values(["s", "t"], ascending=False).index[:k].tolist()


def main() -> None:
    movies, ratings = load_data()
    rng = np.random.default_rng(SEED)

    counts = ratings.groupby("userId").size()
    eligible = counts[counts >= max(GIVEN) + MIN_TEST].index.to_numpy()
    test_users = rng.choice(eligible, size=min(N_USERS, len(eligible)), replace=False)

    others = ratings[~ratings["userId"].isin(test_users)]
    features = build_features(movies, others)
    popularity = popularity_score(features)

    methods = ("popularity", "tree", "hybrid")
    rows = []
    for given in GIVEN:
        prec = {m: [] for m in methods}
        rec = {m: [] for m in methods}
        for user in test_users:
            mine = ratings[ratings["userId"] == user].sample(frac=1, random_state=int(user))
            mine = mine[mine["movieId"].isin(features.index)]
            train, test = mine.iloc[:given], mine.iloc[max(GIVEN):]
            relevant = set(test.loc[test["rating"] >= LIKE_THRESHOLD, "movieId"])
            candidates = features.loc[test["movieId"]]
            pop = popularity.loc[candidates.index]

            tree = train_tree(user, train, features)
            p_like = tree_score(tree, candidates)
            scores = {
                "popularity": pop,
                "tree": p_like,
                "hybrid": ALPHA * p_like + (1 - ALPHA) * pop,
            }
            for m in methods:
                p, r = precision_recall_at_k(rank(scores[m], pop), relevant)
                prec[m].append(p)
                rec[m].append(r)
        rows.append({"ratings given": given,
                     **{f"P@{K} {m}": np.mean(prec[m]) for m in methods},
                     **{f"R@{K} {m}": np.mean(rec[m]) for m in methods}})

    table = pd.DataFrame(rows).set_index("ratings given")
    print(f"{len(test_users)} test users, liked = rating >= {LIKE_THRESHOLD:g}\n")
    print(table.round(3).to_string())


if __name__ == "__main__":
    main()