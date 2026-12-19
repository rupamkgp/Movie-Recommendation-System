import csv
import joblib
import numpy as np
import streamlit as st

st.set_page_config(page_title='Movie Recommender', page_icon='🎬', layout="centered")


@st.cache_resource
def load_data():
    with open("Movies_dataset_ct.csv", newline="", encoding="utf-8") as f:
        titles = [row["title"] for row in csv.DictReader(f)]
    X = joblib.load("tfidf_matrix.joblib").astype(np.float32)
    return titles, X


titles, X = load_data()


def recommend(movie, top_n=5):
    idx = titles.index(movie)
    sim_scores = X.dot(X[idx].T).toarray().ravel()
    top_indices = np.argsort(sim_scores)[::-1]

    recommendations = []
    seen = {movie}
    for i in top_indices:
        if i == idx:
            continue
        title = titles[i]
        if title and title not in seen:
            recommendations.append((title, float(sim_scores[i])))
            seen.add(title)
        if len(recommendations) == top_n:
            break
    return recommendations

st.title("🎬 Movie Recommendation System")
st.write("Select a movie to get similar recommendations based on plot overview.")

movie_list = sorted({t for t in titles if t})
selected_movie = st.selectbox("Choose a movie:", movie_list)

if st.button("Recommend"):
    results = recommend(selected_movie, top_n=5)
    st.subheader(f"Top 5 recommendations for **{selected_movie}**:")
    for rank, (title, score) in enumerate(results, start=1):
        st.write(f"**{rank}. {title}** — Similarity Score: `{score:.2f}`")