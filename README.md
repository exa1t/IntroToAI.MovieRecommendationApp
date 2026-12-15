# IT3160E Introduction to AI Project - Movie Recommendation App

Hybrid recommender: a per-user **decision tree** predicts whether a user will
like a movie from its features (genres, year, average rating, popularity), mixed
with a **popularity score**, then filtered by the user's choices. Each
recommendation comes with an explanation read from the tree's decision path.

## Setup
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```
Download the data — see `data/README.md`.

## Run
```bash
streamlit run app.py     # demo
python evaluate.py       # Precision@10 / Recall@10 table
```

## Data
`load_data()` downloads MovieLens latest-small automatically on first run.
If the download fails (for example an SSL/certificate error on some networks),
download it manually:

1. Open https://files.grouplens.org/datasets/movielens/ml-latest-small.zip
2. Unzip it so that `data/ml-latest-small/movies.csv` and `data/ml-latest-small/ratings.csv` exist.

## Results
Evaluated with `python evaluate.py` on 100 test users. Each user's model sees
only their first 10 / 20 / 40 ratings, the rest are the test set, and movie
features and popularity are computed from the other users only.

![Evaluation results](images/evaluation_results.png)

The hybrid model matches the popularity baseline on accuracy (Precision@10 ≈ 0.73–0.75,
Recall@10 ≈ 0.18). Popularity is a strong baseline on MovieLens, and the per-user tree
sees only 10–40 ratings. What the hybrid adds is personalisation, user filters
(genre, year, minimum ratings) and a readable explanation for every recommendation,
taken from the tree's decision path.

## Files and owners
| File | Functions | Owner |
|---|---|---|
| `data.py` | `load_data`, `split_by_user` | Huy |
| `features.py` | `build_features`, `popularity_score` | Lộc |
| `model.py` | `train_tree`, `score` | Khánh |
| `model.py` | `tree_score` | Huy |
| `model.py` | `explain` | Lộc |
| `app.py` | Streamlit UI | Long |
| `evaluate.py` | metrics | Huy |

## Workflow
- Each member worked on their own branch (`<name>/<feature>`) and opened a Pull Request into `main`; Khánh reviewed and merged.
- Function signatures and column names were fixed in the skeleton so everyone could work in parallel.
- Build order: skeleton → `data.py`, `build_features`, `popularity_score` → `tree_score`, `train_tree`, `score`, `explain`, `app.py`, `evaluate.py`.

## Team

| Member | Student ID | Role | Tasks |
|---|---|---|---|
| Dao Gia Khanh | 202516662 | Member | Project skeleton and module interfaces; `model.py`: `train_tree`, `score`; fixed `data.py` to the data contract and integrated `evaluate.py`; repo setup, Git workflow, code reviews and merges; ran the evaluation; checked the technical content of the report and slides |
| Nguyen Gia Huy | 202516660 | Member | `data.py`: MovieLens loading with automatic download; `model.py`: `tree_score`; `evaluate.py`: evaluation protocol (popularity vs tree vs hybrid, Precision@10 / Recall@10 with 10/20/40 given ratings); wrote the report; slides 4–6 (system flow, decision tree, scoring and filters) |
| Bui Duc Long | 202516666 | Member | `app.py`: Streamlit demo (user selection, genre/year/popularity filters, alpha slider, recommendation table with explanations); app screenshots for the report; slides 1–3 (title, problem, data) |
| Le Xuan Loc | 202516665 | Member | `features.py`: `build_features` (genre one-hot, year, average rating, rating count), `popularity_score` (Bayesian weighted rating); `explain` (reasons from the tree's decision path); proofread the report; slides 7–9 (live demo, results, conclusion) |
