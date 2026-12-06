from fastapi import FastAPI, HTTPException
import numpy as np
import pandas as pd

from src.poster_service import get_movie_poster
from scipy.sparse import load_npz
from src.content_based import prepare_content, recommend
from src.config import PROCESSED_DATA_DIR,LINKS_PARQUET
from src.hybrid import (recommend_hybrid_for_user,get_detailed_recommendations)
from src.recommend import load_recommendation_data
from src.cold_start import (build_popularity_ranking,recommend_popular_movies)


app = FastAPI(
    title="AI Recommendation Platform",
    description="Hybrid Movie Recommendation API",
    version="1.0.0"
)


# --------------------------------------------------
# Load model artifacts once when the API starts
# --------------------------------------------------

# Existing evaluation recommendations and movie metadata.
evaluation_recommendations, movie_metadata = (
    load_recommendation_data()
)

# Load IMDb IDs for movie poster retrieval.
links_df = pd.read_parquet(LINKS_PARQUET,columns=["movieId", "imdbId"])

# Remove movies without a valid IMDb ID.
links_df = links_df.dropna(subset=["imdbId"]).copy()

# Convert IMDb IDs into OMDb-compatible format.
links_df["imdbId"] = (links_df["imdbId"].astype("int64").astype(str).str.zfill(7).radd("tt"))

# Training user-item matrix.
train_matrix = load_npz(
    PROCESSED_DATA_DIR / "cf" / "user_item_matrix.npz"
)

# Training user IDs.
user_ids = np.load(
    PROCESSED_DATA_DIR / "cf" / "user_ids.npy"
)

# Training movie IDs.
train_movie_ids = np.load(
    PROCESSED_DATA_DIR / "cf" / "movie_ids.npy"
)

# Reconstruct user ID-to-index mapping.
user_to_idx = {
    user_id: idx
    for idx, user_id in enumerate(user_ids)
}

# Training ratings.
train_ratings = pd.read_parquet(
    PROCESSED_DATA_DIR / "train_ratings.parquet"
)

# Build global popularity ranking once at API startup.
popularity_ranking = build_popularity_ranking(
    train_ratings,
    movie_metadata
)

# Load fitted TF-IDF matrix.
tfidf_matrix = load_npz(
    PROCESSED_DATA_DIR / "cbf" / "tfidf_matrix.npz"
)

# Prepare movie metadata for CBF.
cbf_df = prepare_content(movie_metadata)

# Reconstruct movie ID-to-index mapping.
cbf_movie_to_idx = {
    movie_id: idx
    for idx, movie_id in enumerate(cbf_df["movieId"])
}

# --------------------------------------------------
# Basic endpoints
# --------------------------------------------------

@app.get("/")
def home():
    return {
        "message": "AI Recommendation Platform API is running"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy"
    }


# --------------------------------------------------
# Dynamic personalized hybrid recommendations
# --------------------------------------------------

def add_poster_urls(recommendations):
    """
    Attach IMDb IDs and poster URLs to recommendation records.
    """

    recommendations = recommendations.copy()

    # Attach IMDb IDs using MovieLens movie IDs.
    recommendations = recommendations.merge(
        links_df,
        on="movieId",
        how="left"
    )

    # Retrieve poster URLs.
    recommendations["poster_url"] = (
        recommendations["imdbId"]
        .apply(
            lambda imdb_id: (
                get_movie_poster(imdb_id)
                if pd.notna(imdb_id)
                else None
            )
        )
    )

    return recommendations


@app.get("/recommendations/{user_id}")
def get_recommendations(user_id: int):

    # Check whether the user exists in the training data.
    if user_id not in user_to_idx:
        return {
            "user_id": user_id,
            "message": "User not found in training data.",
            "recommendations": []}

    # Identify the user's positive rating history.
    user_history = train_ratings[
        train_ratings["userId"] == user_id
    ]

    positive_ratings = user_history[
        user_history["rating"] >= 4.0
    ]

    # Use popularity-based recommendations when history is insufficient.
    if len(positive_ratings) < 3:

        watched_movie_ids = user_history["movieId"].unique()
        recommendations = recommend_popular_movies(
            popularity_ranking=popularity_ranking,
            top_n=10,
            watched_movie_ids=watched_movie_ids
        )

        recommendations = add_poster_urls(recommendations)

        return {
            "user_id": user_id,
            "recommendation_type": "popularity_fallback",
            "message": (
                "Insufficient positive rating history. "
                "Popular movies recommended instead."
            ),
            "recommendations": recommendations.to_dict(
                orient="records"
            )
        }

    # Generate personalized hybrid recommendations.
    user_recommendations = recommend_hybrid_for_user(
        user_id=user_id,
        train_matrix=train_matrix,
        user_to_idx=user_to_idx,
        train_movie_ids=train_movie_ids,
        train_ratings=train_ratings,
        cbf_df=cbf_df,
        tfidf_matrix=tfidf_matrix,
        cbf_movie_to_idx=cbf_movie_to_idx
    )

    if user_recommendations.empty:
        return {
            "user_id": user_id,
            "message": "No recommendations available for this user.",
            "recommendations": []
        }

    # Add movie titles and genres.
    detailed_recommendations = (
        get_detailed_recommendations(
            user_id,
            user_recommendations,
            movie_metadata
        )
    )

    detailed_recommendations = add_poster_urls(detailed_recommendations)

    return {
        "user_id": user_id,
        "recommendations": detailed_recommendations.to_dict(
            orient="records"
        )
    }


# --------------------------------------------------
# Frozen evaluation recommendations
# --------------------------------------------------

@app.get("/evaluation-recommendations/{user_id}")
def get_evaluation_recommendations(user_id: int):

    user_recommendations = get_detailed_recommendations(
        user_id,
        evaluation_recommendations,
        movie_metadata
    )

    if user_recommendations.empty:
        return {
            "user_id": user_id,
            "message": "No evaluation recommendations available.",
            "recommendations": []
        }

    return {
        "user_id": user_id,
        "recommendations": user_recommendations.to_dict(
            orient="records"
        )
    }

@app.get("/similar-movies")
def get_similar_movies(
    title: str,
    year: int | None = None
):
    # Generate movie-to-movie recommendations.
    results = recommend(
        movie=title,
        cbf_df=cbf_df,
        tfidf_matrix=tfidf_matrix,
        cbf_movie_to_idx=cbf_movie_to_idx,
        year=year
    )

    # Handle movie not found.
    if isinstance(results, str):
        raise HTTPException(
            status_code=404,
            detail=results
        )

    # Handle multiple matching movies.
    if isinstance(results, pd.DataFrame) and "similarity_score" not in results.columns:
        return {
            "message": "Multiple movies found. Specify the release year.",
            "matching_movies": results.to_dict(orient="records")
        }

    # Handle no recommendations.
    if results.empty:
        return {
            "title": title,
            "recommendations": []
        }

    results = add_poster_urls(results)

    return {
        "title": title,
        "year": year,
        "recommendations": results.to_dict(orient="records")
    }

@app.get("/cold-start/new-user")
def recommend_for_new_user(top_n: int = 10):

    # Validate the requested recommendation count.
    if top_n < 1 or top_n > 50:
        raise HTTPException(
            status_code=400,
            detail="top_n must be between 1 and 50."
        )

    # Generate popularity-based recommendations.
    recommendations = recommend_popular_movies(
        popularity_ranking=popularity_ranking,
        top_n=top_n
    )

    recommendations = add_poster_urls(recommendations)

    return {
        "recommendation_type": "popularity_based",
        "message": "Popular movies recommended for a new user.",
        "recommendations": recommendations.to_dict(
            orient="records"
        )
    }
