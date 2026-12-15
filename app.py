"""Streamlit demo.   OWNER: Long        Run:  streamlit run app.py

Sidebar: pick a userId, genres (multiselect), year range slider, min #ratings,
alpha slider (tree vs popularity), k.
Main: table of recommendations (title, genres, year, final score) and, for each
row, an expander with model.explain(...).
Cache load_data / build_features with @st.cache_data so the demo is fast.
"""
import streamlit as st

from data import load_data
from features import build_features, popularity_score
from model import Filters, explain, score, train_tree

st.set_page_config(page_title="Movie Recommender", layout="wide")
st.title("Movie Recommender")

# TODO(Long): build the UI described above.
st.info("App not built yet.")
