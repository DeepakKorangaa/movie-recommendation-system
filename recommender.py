import pandas as pd

from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


BASE_DIR = Path(__file__).resolve().parent


def load_data():

    df = pd.read_csv(
        BASE_DIR / "data" / "movies.csv",
        dtype=str
    )

    df = df.dropna(subset=["title"])
    df = df.fillna("")

    df["title"] = df["title"].str.strip()

    df = df.drop_duplicates(subset="title")

    df = df.reset_index(drop=True)

    df["genres"] = df["genres"].str.replace(
        "|", " ", regex=False
    )

    df["tags"] = (
        df["genres"] + " " + df["keywords"]
    ).str.lower()

    return df


def build_model(df):

    tfidf = TfidfVectorizer()

    vectors = tfidf.fit_transform(df["tags"])

    return vectors


def recommend(movie, df, vectors, n=5):

    if movie not in df["title"].values:
        return []

    index = df[df["title"] == movie].index[0]

    scores = cosine_similarity(
        vectors[index],
        vectors
    ).flatten()

    ranked_movies = sorted(
        enumerate(scores),
        key=lambda x: x[1],
        reverse=True
    )

    results = []

    for i, score in ranked_movies:

        if i != index and score > 0:

            results.append({
                "title": df.iloc[i]["title"],
                "genres": df.iloc[i]["genres"],
                "similarity": round(float(score), 3)
            })

        if len(results) == n:
            break

    return results