
from pathlib import Path

import pandas as pd


# --------------------------------------------------
# Project paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

PROCESSED_DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"
DEMO_DATA_DIR = PROCESSED_DATA_DIR / "demo"

DEMO_DATA_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# Load existing project artifacts
# --------------------------------------------------

def load_source_data():

    """Load only the source files required for the lightweight API."""

    recommendations = pd.read_parquet(MODEL_DIR / "hybrid_recommendations.parquet")

    movie_metadata = pd.read_parquet(PROCESSED_DATA_DIR / "movie_metadata.parquet",columns=["movieId", "title", "genres", "Year"])

    train_ratings = pd.read_parquet(PROCESSED_DATA_DIR / "train_ratings.parquet",columns=["userId", "movieId", "rating"])

    links = pd.read_parquet(PROCESSED_DATA_DIR / "links.parquet",columns=["movieId", "imdbId"])

    return recommendations, movie_metadata, train_ratings, links


# --------------------------------------------------
# Prepare precomputed hybrid recommendations
# --------------------------------------------------

def prepare_demo_recommendations(recommendations, movie_metadata):

    """Attach movie details to the precomputed hybrid recommendations."""

    demo_recommendations = recommendations.merge(movie_metadata,on="movieId",how="left")

    demo_recommendations = demo_recommendations[
        [
            "userId",
            "movieId",
            "title",
            "genres",
            "Year",
            "hybrid_score"
        ]
    ]

    demo_recommendations = demo_recommendations.sort_values(["userId", "hybrid_score"],ascending=[True, False]).reset_index(drop=True)

    return demo_recommendations


# --------------------------------------------------
# Prepare popularity recommendations
# --------------------------------------------------

def prepare_demo_popularity(train_ratings, movie_metadata):

    """Calculate the global popularity ranking."""

    popularity = (train_ratings.groupby("movieId").size().reset_index(name="rating_count"))

    popularity = popularity.merge(movie_metadata,on="movieId",how="left")

    popularity = popularity.sort_values("rating_count",ascending=False).reset_index(drop=True)

    return popularity[
        ["movieId", "title", "genres", "Year", "rating_count"]
    ]


# --------------------------------------------------
# Prepare user statistics
# --------------------------------------------------

def prepare_demo_user_stats(train_ratings):

    """Calculate positive rating counts for each user."""

    positive_ratings = train_ratings[train_ratings["rating"] >= 4.0]

    user_stats = (positive_ratings.groupby("userId").size().reset_index(name="positive_rating_count"))

    return user_stats


# --------------------------------------------------
# Prepare IMDb links for poster retrieval
# --------------------------------------------------

def prepare_demo_links(links):

    """Clean IMDb IDs for OMDb poster lookup."""

    demo_links = links.dropna(subset=["imdbId"]).copy()

    demo_links["imdbId"] = (demo_links["imdbId"].astype("int64").astype(str).str.zfill(7).radd("tt"))

    return demo_links[["movieId", "imdbId"]]


# --------------------------------------------------
# Save lightweight artifacts
# --------------------------------------------------

def save_demo_artifacts(demo_recommendations,demo_popularity,demo_user_stats,demo_links):
    demo_recommendations.to_parquet(DEMO_DATA_DIR / "demo_recommendations.parquet",index=False)

    demo_popularity.to_parquet(DEMO_DATA_DIR / "demo_popularity.parquet",index=False)

    demo_user_stats.to_parquet(DEMO_DATA_DIR / "demo_user_stats.parquet",index=False)

    demo_links.to_parquet(DEMO_DATA_DIR / "demo_links.parquet",index=False)

    print("\nDemo artifacts saved successfully.")


# --------------------------------------------------
# Main execution
# --------------------------------------------------

def main():

    print("Loading source data...")

    (recommendations,movie_metadata,train_ratings,links) = load_source_data()

    print("Preparing demo recommendations...")
    demo_recommendations = prepare_demo_recommendations(recommendations,movie_metadata)

    print("Preparing popularity ranking...")
    demo_popularity = prepare_demo_popularity(train_ratings,movie_metadata)

    print("Preparing user statistics...")
    demo_user_stats = prepare_demo_user_stats(train_ratings)

    print("Preparing IMDb links...")
    demo_links = prepare_demo_links(links)

    save_demo_artifacts(demo_recommendations,demo_popularity,demo_user_stats,demo_links)

    print("\nArtifact summary:")
    print("Hybrid recommendations:",demo_recommendations.shape)
    print("Popularity ranking:",demo_popularity.shape)
    print("User statistics:",demo_user_stats.shape)
    print("IMDb links:",demo_links.shape)

    print("\nOutput directory:")
    print(DEMO_DATA_DIR)


if __name__ == "__main__":
    main()
