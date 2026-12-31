from pathlib import Path
import streamlit as st
import pandas as pd
import joblib
import ast

from sklearn.metrics.pairwise import cosine_similarity


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="CineMatch",
    page_icon="🎬",
    layout="wide"
)


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #10121c;
}

h1 {
    color: #a78bfa;
    font-size: 48px !important;
}

h2, h3 {
    color: #e2e8f0;
}

.stButton > button {
    background-color: #7c3aed;
    color: white;
    border: none;
    border-radius: 8px;
    padding: 10px 25px;
    font-weight: bold;
}

.stButton > button:hover {
    background-color: #6d28d9;
    color: white;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# LOAD DATA AND MODELS
# --------------------------------------------------

@st.cache_resource
def load_data():

    BASE_DIR = Path(__file__).resolve().parent.parent

    movies = pd.read_csv(
        BASE_DIR / "datasets" / "movies_clean.csv"
    )

    movies['genres'] = movies['genres'].apply(
        ast.literal_eval
        if isinstance(movies['genres'].iloc[0], str)
        else lambda x: x
    )

    tfidf = joblib.load(
        BASE_DIR / "models" / "tfidf_vectorizer.pkl"
    )

    tfidf_matrix = joblib.load(
        BASE_DIR / "models" / "tfidf_matrix.pkl"
    )

    return movies, tfidf, tfidf_matrix


try:
    movies, tfidf, tfidf_matrix = load_data()

except Exception as e:
    st.error(f"Error loading project files: {e}")
    st.stop()


# --------------------------------------------------
# APPLICATION HEADER
# --------------------------------------------------

st.title("🎬 CineMatch")

st.subheader(
    "Discover movies similar to your favourites!"
)

st.write(
    "Search for a movie and discover your next favourite."
)

st.divider()


# --------------------------------------------------
# MOVIE SEARCH
# --------------------------------------------------

st.markdown("### 🔍 Find Your Movie")

movie_titles = sorted(
    movies['title'].dropna().unique().tolist(),
    key=str.lower
)

movie_title = st.selectbox(
    "Search Movie",
    options=movie_titles,
    index=None,
    placeholder="Start typing a movie name...",
    help="Type a few letters to find your movie."
)

language_filter = st.checkbox(
    "Show movies in the same language"
)

recommend_button = st.button(
    "🎬 Recommend Movies"
)


# --------------------------------------------------
# RECOMMENDATION SYSTEM
# --------------------------------------------------

if recommend_button:

    if movie_title is None:

        st.warning("Please select a movie first.")

    else:

        movie_matches = movies[
            movies['title'].str.lower() ==
            movie_title.lower()
        ]

        if movie_matches.empty:

            st.error("Movie not found!")

        else:

            movie_index = movie_matches.index[0]

            movie_genres = set(
                movies.loc[movie_index, 'genres']
            )

            selected_language = movies.loc[
                movie_index, 'original_language'
            ]

            # Calculate cosine similarity
            similarity_scores = cosine_similarity(
                tfidf_matrix[movie_index],
                tfidf_matrix
            ).flatten()

            # Count shared genres
            shared_genres = movies['genres'].apply(
                lambda x: len(
                    movie_genres.intersection(set(x))
                )
            )

            # Filter recommendation candidates
            candidate_mask = (
                (shared_genres >= 2) &
                (movies['vote_average'] >= 5.0) &
                (movies.index != movie_index)
            )

            # Apply language filter
            if language_filter:

                candidate_mask &= (
                    movies['original_language'] ==
                    selected_language
                )

            candidate_indices = movies.index[
                candidate_mask
            ].tolist()

            # Sort by similarity
            candidate_indices = sorted(
                candidate_indices,
                key=lambda i: similarity_scores[i],
                reverse=True
            )

            # Get recommendations
            recommendations = movies.loc[
                candidate_indices,
                [
                    'title',
                    'original_language',
                    'genres',
                    'vote_average'
                ]
            ].copy()

            recommendations['similarity_score'] = [
                similarity_scores[i]
                for i in candidate_indices
            ]

            recommendations = (
                recommendations
                .drop_duplicates(subset='title')
                .head(10)
            )

            # Display results
            st.divider()

            st.success(
                f"Recommendations for **{movie_title}**"
            )

            if recommendations.empty:

                st.info(
                    "No suitable recommendations found. "
                    "Try another movie or disable the language filter."
                )

            else:

                st.markdown("### 🍿 Movies You Might Like")

                for index, movie in recommendations.iterrows():

                    with st.container(border=True):

                        st.subheader(
                            f"🎬 {movie['title']}"
                        )

                        col1, col2, col3 = st.columns(3)

                        with col1:

                            st.write(
                                f"**Language:** "
                                f"{movie['original_language']}"
                            )

                        with col2:

                            st.write(
                                f"**Rating:** ⭐ "
                                f"{movie['vote_average']:.1f}/10"
                            )

                        with col3:

                            st.write(
                                f"**Similarity:** "
                                f"{movie['similarity_score']:.2%}"
                            )

                        st.write(
                            "**Genres:** "
                            + ", ".join(movie['genres'])
                        )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "🎬 CineMatch | Content-Based Movie Recommendation System"
)
