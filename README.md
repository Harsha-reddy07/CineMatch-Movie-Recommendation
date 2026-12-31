# CineMatch – Movie Recommendation System

CineMatch is a content-based movie recommendation system that suggests movies similar to a user-selected movie. It uses movie genres, plot descriptions, taglines and keywords to identify similarities between movies.

The recommendation engine is built using TF-IDF vectorization and cosine similarity, with an interactive interface developed using Streamlit.

## Application Preview

![CineMatch Application](screenshots/cinematch-demo.png)

## Features

- Search and select movies from a dataset of over 45,000 movies.
- Get up to 10 similar movie recommendations.
- Filter recommendations by original language.
- View movie ratings, genres, language and similarity scores.
- Interactive Streamlit interface.

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- TF-IDF Vectorization
- Cosine Similarity
- Streamlit
- Joblib
- Jupyter Notebook

## How It Works

1. Movie data is cleaned and preprocessed.
2. Genres, plot descriptions, taglines and keywords are combined to create text features.
3. TF-IDF vectorization converts the text features into numerical representations.
4. Cosine similarity calculates how closely movies are related.
5. Recommendations are filtered based on shared genres, ratings and optional language preferences.
6. The most similar movies are displayed to the user.

## Project Structure

```text
CineMatch-Movie-Recommendation/
│
├── app/
│   └── app.py
│
├── datasets/
│   └── movies_clean.csv
│
├── models/
│   ├── tfidf_matrix.pkl
│   └── tfidf_vectorizer.pkl
│
├── Notebooks/
│   └── 01_data_exploration.ipynb
│
├── screenshots/
│   └── cinematch-demo.png
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Dataset

The project uses a cleaned movie dataset containing over 45,000 movie records. It includes movie titles, genres, descriptions, keywords, ratings and language information.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Harsha-reddy07/CineMatch-Movie-Recommendation.git
```

### 2. Navigate to the project directory

```bash
cd CineMatch-Movie-Recommendation
```

### 3. Install the required dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run app/app.py
```

## Recommendation Method

**TF-IDF Vectorization:** Converts movie-related text into numerical vectors, giving importance to relevant words across the dataset.

**Cosine Similarity:** Measures the similarity between movie vectors to identify movies with similar content.