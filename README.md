# 🎬 Content-Based Movie Recommendation System

A content-based movie recommendation system built with Python, Scikit-learn, and Streamlit. It analyzes movie plot overviews using TF-IDF vectorization and cosine similarity to recommend the top 5 most similar movies.

**🚀 Live Demo:** https://movie-recommendation-system-bkrl.onrender.com/

## 📊 Dataset
- **Name:** TMDB 10000 Movies Dataset
- **Source:** [Kaggle — TMDB 10000 Movies Dataset](https://www.kaggle.com/datasets/nagrajdesai/latest-10000-movies-dataset-from-tmdb)
- **Size:** 10,000 movies
- **Key Columns Used:**
  - `title` — Movie identifier
  - `overview` — Plot summary used to generate text features (`clean_text`)

## ⚙️ How It Works
1. **Data Loading & Exploration:** Inspected dataset shape, missing values, and metadata (`Task 1`).
2. **Text Preprocessing:** Cleaned movie overviews into a normalized `clean_text` column (`Task 2`).
3. **TF-IDF Vectorization:** Converted `clean_text` into a `(10000, 5000)` TF-IDF feature matrix using `TfidfVectorizer(max_features=5000, ngram_range=(1, 2))` and saved the artifacts with `joblib` (`Task 3`).
4. **Similarity Computation:** Computed pairwise **cosine similarity** across all 10,000 movie vectors (`Task 4`).
5. **Recommendation Engine:** Built a `recommend(movie, top_n=5)` function that returns the top 5 unique similar movies along with their similarity scores (`Task 5` / `recommender.py`).
6. **Streamlit Web UI:** Built an interactive interface with a searchable movie dropdown and recommendation display (`app.py`).

## 📁 Project Structure
```text
MovieRecomendation/
├── Task 1: Load & Understand Dataset.ipynb
├── Task 2: Text Preprocessing for Recommendation.ipynb
├── Task 3: Vectorization using TF-IDF.ipynb
├── Task 4: Similarity Computation.ipynb
├── Task 5: Build Recommendation Function.ipynb
├── Movies_dataset.csv
├── Movies_dataset_ct.csv
├── tfidf_matrix.joblib
├── tfidf_vectorizer.joblib
├── app.py
├── requirements.txt
└── README.md