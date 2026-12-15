# IT3160E Introduction to AI Project - Movie Recommendation App

Hybrid recommender: for each user, a **decision tree** (entropy / information gain, as in ID3)
predicts whether they will like a movie from its features (genres, year, average rating,
number of ratings). That prediction is mixed with a **popularity score**, and the
result is filtered by the user's choices. Each recommendation comes with an
explanation read from the tree's decision path.

## Team

| Member | Student ID | Role | Tasks |
|---|---|---|---|
| Nguyen Gia Huy | 202516660 | Member | `data.py`: MovieLens loading with automatic download; `model.py`: `tree_score`; `evaluate.py`: evaluation protocol (popularity vs tree vs hybrid, Precision@10 / Recall@10 with 10/20/40 given ratings); wrote the report; slides 4–6 (system flow, decision tree, scoring and filters) |
| Dao Gia Khanh | 202516662 | Member | Project skeleton and module interfaces; `model.py`: `train_tree`, `score`; fixed `data.py` to the data contract and integrated `evaluate.py`; repo setup, Git workflow, code reviews and merges; ran the evaluation; checked the technical content of the report and slides |
| Bui Duc Long | 202516666 | Member | `app.py`: Streamlit demo (user selection, genre/year/popularity filters, alpha slider, recommendation table with explanations); app screenshots for the report; slides 1–3 (title, problem, data) |
| Le Xuan Loc | 202516665 | Member | `features.py`: `build_features` (genre one-hot, year, average rating, rating count), `popularity_score` (weighted average rating smoothed toward the overall mean); `explain` (reasons from the tree's decision path); proofread the report; slides 7–9 (live demo, results, conclusion) |

## Repository structure
```
sourcecode/   Python code (app.py, data.py, features.py, model.py, evaluate.py)
report/       Final report (PDF and DOCX)
images/       Evaluation results figure
data/         MovieLens dataset (downloaded on first run, not committed)
requirements.txt
```

## Setup
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```
The dataset is downloaded on first run — see **Data** below.

## Run
Run both commands from the repository root:
```bash
streamlit run sourcecode/app.py     # demo
python sourcecode/evaluate.py       # Precision@10 / Recall@10 table
```

## How it works
1. **Features** (`features.py`): one row per movie with one-hot genres, release year,
   average rating and number of ratings.
2. **Popularity** (`features.py`): a weighted average that pulls movies with few ratings
   toward the overall mean, then scaled to $[0, 1]$:
   $$\text{WR} = \frac{v}{v+m}R + \frac{m}{v+m}C$$
   where $v$ is the number of ratings, $R$ the movie's average rating, $C$ the mean
   rating over all movies and $m = 20$ a smoothing constant.
3. **Decision tree** (`model.py`): for each user, the movies they rated are labelled
   liked (rating $\ge 4$) or not, and a tree is trained on the movie features with
   `criterion="entropy"` (splits chosen by information gain, as in ID3).
   scikit-learn's tree also splits numeric features on thresholds such as `year <= 1995`,
   the extension C4.5 added to ID3. `max_depth=4` and `min_samples_leaf=5` act as
   pre-pruning against overfitting, since each user has only tens of ratings; they are
   reasonable defaults, not tuned values.
4. **Score** (`model.py`): movies the user has not rated are ranked by
   $$\text{final} = \alpha \cdot P(\text{like}) + (1-\alpha)\cdot\text{popularity}, \quad \alpha = 0.7$$
   then filtered by plain conditions on the feature table (genres, year range,
   minimum number of ratings).
5. **Explanation** (`model.py`): the conditions on the tree's decision path for that
   movie, e.g. "avg_rating > 3.54, genre_Horror = 0".

## Data
`load_data()` downloads MovieLens latest-small automatically on first run into `data/`
at the repository root.
If the download fails (for example an SSL/certificate error on some networks),
download it manually:

1. Open https://files.grouplens.org/datasets/movielens/ml-latest-small.zip
2. Unzip it so that `data/ml-latest-small/movies.csv` and `data/ml-latest-small/ratings.csv` exist.

## Results
Evaluated with `python sourcecode/evaluate.py` on 100 test users, using Precision@10 and
Recall@10, standard ranking metrics from information retrieval. Each user's model sees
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
| `sourcecode/data.py` | `load_data`, `split_by_user` | Huy |
| `sourcecode/features.py` | `build_features`, `popularity_score` | Lộc |
| `sourcecode/model.py` | `train_tree`, `score` | Khánh |
| `sourcecode/model.py` | `tree_score` | Huy |
| `sourcecode/model.py` | `explain` | Lộc |
| `sourcecode/app.py` | Streamlit UI | Long |
| `sourcecode/evaluate.py` | metrics | Huy |

## Workflow
- Each member worked on their own branch (`<name>/<feature>`) and opened a Pull Request into `main`; Khánh reviewed and merged.
- Function signatures and column names were fixed in the skeleton so everyone could work in parallel.
- Build order: skeleton → `data.py`, `build_features`, `popularity_score` → `tree_score`, `train_tree`, `score`, `explain`, `app.py`, `evaluate.py`.