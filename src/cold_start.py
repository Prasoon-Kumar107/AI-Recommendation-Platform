import pandas as pd

from src.config import PROCESSED_DATA_DIR

def build_popularity_ranking(train_ratings, movie_metadata):

    # Calculate the number of ratings received by each movie.
    movie_popularity = (
        train_ratings.groupby("movieId")
        .size()
        .reset_index(name="rating_count")
    )

    # Attach movie metadata.
    popular_movies = movie_popularity.merge(
        movie_metadata[["movieId", "title", "genres"]],
        on="movieId",
        how="left"
    )

    # Sort by rating count in descending order.
    popular_movies = popular_movies.sort_values(
        by="rating_count",
        ascending=False
    ).reset_index(drop=True)

    return popular_movies

def recommend_popular_movies(
    popularity_ranking,
    top_n=10,
    watched_movie_ids=None
):

    # Exclude movies already watched by the user, if provided.
    if watched_movie_ids is not None:
        popularity_ranking = popularity_ranking[
            ~popularity_ranking["movieId"].isin(watched_movie_ids)
        ]

    # Retrieve the most popular movies.
    recommendations = popularity_ranking.head(top_n).copy()

    return recommendations.reset_index(drop=True)

def main():

    train_ratings = pd.read_parquet(PROCESSED_DATA_DIR/"train_ratings.parquet")
    movie_metadata = pd.read_parquet(PROCESSED_DATA_DIR/"movie_metadata.parquet")

    popularity_ranking = build_popularity_ranking(train_ratings, movie_metadata)

    new_user_recommendations = recommend_popular_movies(popularity_ranking)

    print(new_user_recommendations.to_string(index=False))

    watched_movie_ids = [318, 356, 296]

    filtered_recommendations = recommend_popular_movies(popularity_ranking,watched_movie_ids=watched_movie_ids)

    print(filtered_recommendations.to_string(index=False))

if __name__ == "__main__":
    main()