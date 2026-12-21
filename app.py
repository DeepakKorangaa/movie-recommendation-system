import streamlit as st

from recommender import (
    load_data,
    build_model,
    recommend
)


st.set_page_config(
    page_title="Movie Recommendation System",
    page_icon="🎬",
    layout="wide"
)


@st.cache_resource
def prepare_model():

    df = load_data()

    vectors = build_model(df)

    return df, vectors


df, vectors = prepare_model()


st.title("🎬 Movie Recommendation System")

st.write(
    "Discover movies similar to your favourite movie."
)

st.divider()


selected_movie = st.selectbox(
    "Select a movie",
    df["title"].values
)


number = st.slider(
    "Number of recommendations",
    min_value=1,
    max_value=10,
    value=5
)


if st.button("Recommend Movies"):

    results = recommend(
        selected_movie,
        df,
        vectors,
        number
    )

    st.subheader("Recommended Movies")

    for i, movie in enumerate(results, start=1):

        with st.container(border=True):

            st.subheader(
                f"{i}. {movie['title']}"
            )

            st.write(
                "Genres:", movie["genres"]
            )

            st.write(
                "Similarity Score:",
                movie["similarity"]
            )

            st.progress(movie["similarity"])

    if not results:
        st.warning("No similar movies found.")


st.divider()

st.caption(
    "Built by Deepak Singh Koranga"
)