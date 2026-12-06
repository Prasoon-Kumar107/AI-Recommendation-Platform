import pandas as pd

from src.config import (MODEL_DIR,PROCESSED_DATA_DIR)
from src.hybrid import (get_detailed_recommendations,display_recommendations)

def load_recommendation_data():
    recommendations = pd.read_parquet(MODEL_DIR / "hybrid_recommendations.parquet")

    # Load movie metadata
    movie_metadata = pd.read_parquet(PROCESSED_DATA_DIR / "movie_metadata.parquet")
    return recommendations, movie_metadata

def recommend_for_user(user_id):
    recommendations, movie_metadata = load_recommendation_data()

    user_recommendations = get_detailed_recommendations(
        user_id,
        recommendations,
        movie_metadata
    )

    display_recommendations(user_recommendations)

def main():
    user_id = int(input("Enter your MovieLens user ID: "))
    recommend_for_user(user_id)


if __name__ == "__main__":
    main()