import streamlit as st
import pandas as pd
import joblib
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title='Movie Recommender',page_icon='🎬',layout="centered")


@st.cache_resource
def load_data():
    df = pd.read_csv("Movies_dataset_ct.csv", usecols=["title"])
    X = joblib.load("tfidf_matrix.joblib")
    return df, X

df, X = load_data()


def recommend(movie, top_n=5):
    idx = df[df["title"] == movie].index[0]
    sim_scores = cosine_similarity(X[idx], X).ravel()
    scores = sorted(
        enumerate(sim_scores),
        key=lambda x: x[1],
        reverse=True
    )

    recommendations = []
    seen = {movie}
    for i, score in scores:
        if i == idx:
            continue
        title = df.iloc[i]["title"]
        if title not in seen:
            recommendations.append((title, score))
            seen.add(title)
        if len(recommendations) == top_n:
            break
    return recommendations

st.title("🎬 Movie Recommendation System")
st.write("Select a movie to get similar recommendations based on plot overview.")

movie_list = sorted(df["title"].dropna().unique().tolist())
selected_movie = st.selectbox("Choose a movie:", movie_list)

if st.button("Recommend"):
    results = recommend(selected_movie, top_n=5)
    st.subheader(f"Top 5 recommendations for **{selected_movie}**:")
    for rank, (title, score) in enumerate(results, start=1):
        st.write(f"**{rank}. {title}** — Similarity Score: `{score:.2f}`")