# Movie Recommender — IT3160E Introduction to AI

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
- Branch per person: `git checkout -b <name>/<feature>` → push → Pull Request into `main`. Khánh merges.
- Don't change a function's signature or the column names in the docstrings without telling the group.
- Order: (1) skeleton ✅ (2) `data.py`, `build_features`, `popularity_score` (3) `tree_score`, `train_tree`, `score`, `explain`, `app.py`, `evaluate.py`.

## Team
Đào Gia Khánh (technical lead) · Huy · Long · Lộc
