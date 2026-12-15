"""Streamlit demo.   OWNER: Long        Run:  streamlit run app.py

Sidebar: pick a userId, genres (multiselect), year range slider, min #ratings,
alpha slider (tree vs popularity), k.
Main: table of recommendations (title, genres, year, final score) and, for each
row, an expander with model.explain(...).
Cache load_data / build_features with @st.cache_data so the demo is fast.
"""
import pandas as pd
import streamlit as st

from data import load_data
from features import build_features, popularity_score
from model import Filters, explain, score, train_tree

st.set_page_config(page_title="Movie Recommender", layout="wide")
st.title("Movie Recommender")


@st.cache_data(show_spinner="Loading data...")
def load_all():
    movies, ratings = load_data()
    features = build_features(movies, ratings)
    popularity = popularity_score(features)
    return movies, ratings, features, popularity


@st.cache_resource(show_spinner=False)
def get_tree(user_id, _ratings, _features):
    # Arguments starting with "_" are not hashed; the tree is cached per user.
    return train_tree(user_id, _ratings, _features)


movies, ratings, features, popularity = load_all()
movies_by_id = movies.set_index("movieId")


st.sidebar.header("Settings")

user_ids = sorted(ratings["userId"].unique().tolist())
user_id = st.sidebar.selectbox("User ID", user_ids, index=0)

genre_options = sorted(c[len("genre_"):] for c in features.columns if c.startswith("genre_"))
genres = st.sidebar.multiselect("Genres (any of)", genre_options)

year_lo, year_hi = int(features["year"].min()), int(features["year"].max())
year_min, year_max = st.sidebar.slider("Year range", year_lo, year_hi, (year_lo, year_hi))

max_n = int(min(features["n_ratings"].max(), 200))
min_ratings = st.sidebar.slider("Min number of ratings", 0, max_n, 0)

alpha = st.sidebar.slider(
    "Alpha (0 = popularity only, 1 = decision tree only)", 0.0, 1.0, 0.7, 0.05
)
k = st.sidebar.slider("Number of recommendations (k)", 5, 50, 10)

user_ratings = ratings[ratings["userId"] == user_id]
st.caption(
    f"User {user_id} has rated {len(user_ratings)} movies "
    f"(average {user_ratings['rating'].mean():.2f})."
)

filters = Filters(
    genres=genres,
    year_min=year_min,
    year_max=year_max,
    min_ratings=min_ratings,
)

try:
    result = score(user_id, ratings, features, popularity, filters, alpha=alpha, k=k)
except ValueError as e:
    st.error(f"Cannot recommend for this user: {e}")
    st.stop()

if result.empty:
    st.warning("No movies match these filters. Try widening the genres, years or min ratings.")
    st.stop()

info = movies_by_id.loc[result.index]
table = pd.DataFrame(
    {
        "Title": info["title"].to_numpy(),
        "Genres": [", ".join(g) if g else "-" for g in info["genres"]],
        "Year": info["year"].astype("Int64").to_numpy(),
        "Final score": result["final"].to_numpy(),
    },
    index=pd.RangeIndex(1, len(result) + 1, name="#"),
)

st.subheader(f"Top {len(table)} recommendations")
st.dataframe(
    table,
    use_container_width=True,
    column_config={
        "Year": st.column_config.NumberColumn("Year", format="%d"),
        "Final score": st.column_config.ProgressColumn(
            "Final score", min_value=0.0, max_value=1.0, format="%.3f"
        ),
    },
)

st.subheader("Why these movies?")
try:
    tree = get_tree(user_id, ratings, features)
except ValueError as e:
    st.error(str(e))
    st.stop()

for rank, (movie_id, row) in enumerate(result.iterrows(), start=1):
    title = movies_by_id.loc[movie_id, "title"]
    with st.expander(f"{rank}. {title}  —  score {row['final']:.3f}"):
        st.write(explain(tree, features, movie_id))
        c1, c2, c3 = st.columns(3)
        c1.metric("Tree (P(like))", f"{row['tree']:.3f}")
        c2.metric("Popularity", f"{row['popularity']:.3f}")
        c3.metric("Final", f"{row['final']:.3f}")