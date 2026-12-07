
from pathlib import Path
import numpy as np
import pandas as pd

from fastapi import FastAPI, HTTPException

from src.poster_service import get_movie_poster


# --------------------------------------------------
# Project paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
DEMO_DATA_DIR = BASE_DIR / "data" / "processed" / "demo"


# --------------------------------------------------
# Load lightweight artifacts
# --------------------------------------------------

print("Loading lightweight recommendation artifacts...")

demo_recommendations = pd.read_parquet(
    DEMO_DATA_DIR / "demo_recommendations.parquet"
)

demo_popularity = pd.read_parquet(
    DEMO_DATA_DIR / "demo_popularity.parquet"
)

demo_user_stats = pd.read_parquet(
    DEMO_DATA_DIR / "demo_user_stats.parquet"
)

demo_links = pd.read_parquet(
    DEMO_DATA_DIR / "demo_links.parquet"
)

demo_similar_movies = pd.read_parquet(
    DEMO_DATA_DIR / "demo_similar_movies.parquet"
)

demo_movie_lookup = pd.read_parquet(
    DEMO_DATA_DIR / "demo_movie_lookup.parquet"
)

# Build user lookup for fast existence checks.
known_users = set(demo_user_stats["userId"])

# Build movie-to-IMDb mapping.
movie_to_imdb = demo_links.set_index("movieId")["imdbId"].to_dict()

# Index similarity records by input movie ID.
demo_similar_movies = (
    demo_similar_movies
    .sort_values(["movieId", "rank"])
    .reset_index(drop=True)
)

similarity_movie_ids = demo_similar_movies["movieId"].to_numpy()

print("Lightweight artifacts loaded successfully.")


# --------------------------------------------------
# FastAPI application
# --------------------------------------------------

app = FastAPI(
    title="Movie Recommendation API - Lightweight Demo",
    description=(
        "Lightweight API serving precomputed hybrid, "
        "popularity-based, and content-based recommendations."
    ),
    version="1.0.0"
)


# --------------------------------------------------
# Helper functions
# --------------------------------------------------

def clean_records(df):
    """Convert pandas records into JSON-compatible dictionaries."""

    return (
        df.astype(object)
        .where(pd.notna(df), None)
        .to_dict(orient="records")
    )


def add_poster_urls(recommendations):
    """Attach IMDb IDs and poster URLs to recommendation records."""

    recommendations = recommendations.copy()

    recommendations["imdbId"] = (
        recommendations["movieId"].map(movie_to_imdb)
    )

    recommendations["poster_url"] = (
        recommendations["imdbId"].apply(
            lambda imdb_id: (
                get_movie_poster(imdb_id)
                if pd.notna(imdb_id)
                else None
            )
        )
    )

    return recommendations


def get_popular_recommendations(top_n=10, watched_movie_ids=None):
    """Retrieve popularity recommendations."""

    ranking = demo_popularity

    if watched_movie_ids is not None:
        ranking = ranking[
            ~ranking["movieId"].isin(watched_movie_ids)
        ]

    return ranking.head(top_n).copy().reset_index(drop=True)


# --------------------------------------------------
# Root endpoint
# --------------------------------------------------

@app.get("/")
def home():

    return {
        "message": "Movie Recommendation API is running.",
        "version": "1.0.0",
        "mode": "lightweight_demo"
    }


# --------------------------------------------------
# Health endpoint
# --------------------------------------------------

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "mode": "lightweight_demo"
    }


# --------------------------------------------------
# Hybrid recommendation endpoint
# --------------------------------------------------

@app.get("/recommendations/{user_id}")
def get_recommendations(user_id: int):

    # Check whether the user exists.
    if user_id not in known_users:
        return {
            "user_id": user_id,
            "message": "User not found in training data.",
            "recommendations": []
        }

    # Retrieve precomputed positive rating count.
    user_stats = demo_user_stats[
        demo_user_stats["userId"] == user_id
    ]

    positive_rating_count = int(
        user_stats["positive_rating_count"].iloc[0]
    )

    # Use popularity fallback for insufficient history.
    if positive_rating_count < 3:

        # The demo artifact does not contain full user history.
        # Therefore, watched-movie filtering is unavailable here.
        recommendations = get_popular_recommendations(top_n=10)

        recommendations = add_poster_urls(recommendations)

        return {
            "user_id": user_id,
            "recommendation_type": "popularity_fallback",
            "message": (
                "Insufficient positive rating history. "
                "Popular movies recommended instead."
            ),
            "recommendations": clean_records(recommendations)
        }

    # Retrieve precomputed hybrid recommendations.
    recommendations = demo_recommendations[
        demo_recommendations["userId"] == user_id
    ].copy()

    if recommendations.empty:
        return {
            "user_id": user_id,
            "message": "No recommendations available for this user.",
            "recommendations": []
        }

    recommendations = add_poster_urls(recommendations)

    return {
        "user_id": user_id,
        "recommendations": clean_records(recommendations)
    }


# --------------------------------------------------
# New-user cold-start endpoint
# --------------------------------------------------

@app.get("/cold-start/new-user")
def recommend_for_new_user(top_n: int = 10):

    if top_n < 1 or top_n > 50:
        raise HTTPException(
            status_code=400,
            detail="top_n must be between 1 and 50."
        )

    recommendations = get_popular_recommendations(
        top_n=top_n
    )

    recommendations = add_poster_urls(recommendations)

    return {
        "recommendation_type": "popularity_based",
        "message": "Popular movies recommended for a new user.",
        "recommendations": clean_records(recommendations)
    }


# --------------------------------------------------
# Similar movies endpoint
# --------------------------------------------------

@app.get("/similar-movies")
def get_similar_movies(
    title: str,
    year: int | None = None
):

    # Normalize the requested title.
    normalized_title = title.lower()

    import re
    import string

    normalized_title = re.sub(
        r"\(\d{4}\)",
        "",
        normalized_title
    )

    normalized_title = normalized_title.translate(
        str.maketrans(" ", " ", string.punctuation)
    )

    normalized_title = re.sub(
        r"\s+",
        " ",
        normalized_title
    ).strip()

    # Match the movie title.
    matched_movies = demo_movie_lookup[
        demo_movie_lookup["normalized_title"] == normalized_title
    ]

    # Apply year filtering when provided.
    if year is not None:
        matched_movies = matched_movies[
            matched_movies["Year"] == year
        ]

    if matched_movies.empty:
        raise HTTPException(
            status_code=404,
            detail="Movie not found."
        )

    if len(matched_movies) > 1:
        return {
            "message": "Multiple movies found. Specify the release year.",
            "matching_movies": clean_records(
                matched_movies[
                    ["movieId", "title", "Year"]
                ]
            )
        }

    # Retrieve the matched movie.
    movie_id = int(matched_movies["movieId"].iloc[0])

    # Retrieve its precomputed recommendations.
    start_idx = np.searchsorted(
    similarity_movie_ids,
    movie_id,
    side="left"
    )

    end_idx = np.searchsorted(
        similarity_movie_ids,
        movie_id,
        side="right"
    )

    results = demo_similar_movies.iloc[start_idx:end_idx].copy()

    if results.empty:
        return {
            "title": title,
            "year": year,
            "recommendations": []
        }

    # Retrieve movie details for similar movies.
    results = results.merge(
        demo_movie_lookup,
        left_on="similar_movieId",
        right_on="movieId",
        how="left"
    )

    results = results[
        [
            "similar_movieId",
            "title",
            "genres",
            "Year",
            "similarity_score"
        ]
    ].rename(
        columns={
            "similar_movieId": "movieId"
        }
    )

    results = add_poster_urls(results)

    return {
        "title": title,
        "year": year,
        "recommendations": clean_records(results)
    }
