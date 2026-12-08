
import pandas as pd

from src.cold_start import build_popularity_ranking,recommend_popular_movies


def test_build_popularity_ranking_sorts_by_rating_count():

    train_ratings = pd.DataFrame({
        "movieId": [1, 1, 1, 2, 2, 3]
    })

    movie_metadata = pd.DataFrame({
        "movieId": [1, 2, 3],
        "title": ["Movie A", "Movie B", "Movie C"],
        "genres": ["Action", "Comedy", "Drama"]
    })

    result = build_popularity_ranking(
        train_ratings,
        movie_metadata
    )

    assert result["movieId"].tolist() == [1, 2, 3]
    assert result["rating_count"].tolist() == [3, 2, 1]

def test_recommend_popular_movies_excludes_watched_movies():

    popularity_ranking = pd.DataFrame({
        "movieId": [1, 2, 3, 4],
        "rating_count": [100, 90, 80, 70],
        "title": ["A", "B", "C", "D"],
        "genres": ["Action", "Drama", "Comedy", "Thriller"]
    })

    result = recommend_popular_movies(
        popularity_ranking,
        top_n=3,
        watched_movie_ids=[1, 3]
    )

    assert result["movieId"].tolist() == [2, 4]
    assert not result["movieId"].isin([1, 3]).any()
