import numpy as np

import data
import recommender

K = 10
GIVEN = (10, 20, 40)


def main():
    movies, ratings = data.load()
    rng = np.random.default_rng(0)

    users = ratings.groupby("userId").size()
    eligible = users[users >= max(GIVEN) + 20].index.to_numpy()
    test_users = rng.choice(eligible, size=min(100, len(eligible)), replace=False)

    # Popularity and averages come only from the other users (no leakage).
    features = recommender.build_features(movies, ratings[~ratings["userId"].isin(test_users)])

    print(f"{len(test_users)} test users, precision@{K} (liked = 4 stars or more)\n")
    print(f"{'ratings given':>13} {'popular':>9} {'tree':>9} {'hybrid':>9}")
    for given in GIVEN:
        results = {"popular": [], "tree": [], "hybrid": []}
        for user in test_users:
            mine = ratings[ratings["userId"] == user].sample(frac=1, random_state=int(user))
            train, test = mine.iloc[:given], mine.iloc[max(GIVEN):]
            feedback = dict(zip(train["movieId"], train["rating"] >= 4))
            liked = set(test.loc[test["rating"] >= 4, "movieId"])
            for method, values in results.items():
                scores = recommender.score(features, feedback, method)
                top = scores.loc[test["movieId"]].nlargest(K).index
                values.append(len(liked & set(top)) / K)
        means = " ".join(f"{np.mean(v):9.3f}" for v in results.values())
        print(f"{given:>13} {means}")


if __name__ == "__main__":
    main()
