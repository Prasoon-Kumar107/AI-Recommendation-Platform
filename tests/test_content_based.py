
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from src.content_based import recommend_user_cbf


def test_recommend_user_cbf_excludes_watched_movies():
    cbf_df = pd.DataFrame({
        "movieId": [101, 102, 103, 104],
        "title": ["Movie A", "Movie B", "Movie C", "Movie D"],
        "genres": ["Drama", "Drama", "Comedy", "Drama"]
    })

    tfidf_matrix = csr_matrix([
        [1.0, 0.0],
        [0.8, 0.2],
        [0.0, 1.0],
        [0.9, 0.1]
    ])

    movie_to_idx = {
        101: 0,
        102: 1,
        103: 2,
        104: 3
    }

    train_ratings = pd.DataFrame({
        "userId": [1, 1],
        "movieId": [101, 104],
        "rating": [5.0, 2.0]
    })

    recommendations = recommend_user_cbf(
        user_id=1,
        train_ratings=train_ratings,
        cbf_df=cbf_df,
        tfidf_matrix=tfidf_matrix,
        cbf_movie_to_idx=movie_to_idx,
        top_n=3
    )

    assert recommendations["movieId"].tolist() == [102]
    assert 101 not in recommendations["movieId"].values
    assert 104 not in recommendations["movieId"].values
    assert recommendations.iloc[0]["similarity_score"] > 0


def test_recommend_user_cbf_returns_empty_when_no_liked_movies():
    cbf_df = pd.DataFrame({
        "movieId": [101, 102],
        "title": ["Movie A", "Movie B"],
        "genres": ["Drama", "Comedy"]
    })

    tfidf_matrix = csr_matrix([
        [1.0, 0.0],
        [0.0, 1.0]
    ])

    train_ratings = pd.DataFrame({
        "userId": [1],
        "movieId": [101],
        "rating": [2.0]
    })

    recommendations = recommend_user_cbf(
        user_id=1,
        train_ratings=train_ratings,
        cbf_df=cbf_df,
        tfidf_matrix=tfidf_matrix,
        cbf_movie_to_idx={101: 0, 102: 1},
        top_n=3
    )

    assert recommendations.empty
    assert "movieId" in recommendations.columns
    assert "similarity_score" in recommendations.columns


def test_recommend_user_cbf_returns_empty_when_liked_movies_missing_from_catalog():
    cbf_df = pd.DataFrame({
        "movieId": [101, 102],
        "title": ["Movie A", "Movie B"],
        "genres": ["Drama", "Comedy"]
    })

    tfidf_matrix = csr_matrix([
        [1.0, 0.0],
        [0.0, 1.0]
    ])

    train_ratings = pd.DataFrame({
        "userId": [1],
        "movieId": [999],
        "rating": [5.0]
    })

    recommendations = recommend_user_cbf(
        user_id=1,
        train_ratings=train_ratings,
        cbf_df=cbf_df,
        tfidf_matrix=tfidf_matrix,
        cbf_movie_to_idx={101: 0, 102: 1},
        top_n=3
    )

    assert recommendations.empty
    assert list(recommendations.columns) == [
        "movieId", "title", "genres", "similarity_score"
    ]


def test_recommend_user_cbf_respects_top_n_and_similarity_order():
    cbf_df = pd.DataFrame({
        "movieId": [101, 102, 103, 104],
        "title": ["Movie A", "Movie B", "Movie C", "Movie D"],
        "genres": ["Drama", "Drama", "Drama", "Drama"]
    })

    tfidf_matrix = csr_matrix([
        [1.0, 0.0],
        [0.9, 0.1],
        [0.7, 0.3],
        [0.0, 1.0]
    ])

    train_ratings = pd.DataFrame({
        "userId": [1],
        "movieId": [101],
        "rating": [5.0]
    })

    recommendations = recommend_user_cbf(
        user_id=1,
        train_ratings=train_ratings,
        cbf_df=cbf_df,
        tfidf_matrix=tfidf_matrix,
        cbf_movie_to_idx={101: 0, 102: 1, 103: 2, 104: 3},
        top_n=2
    )

    assert len(recommendations) == 2
    assert recommendations["movieId"].tolist() == [102, 103]

    scores = recommendations["similarity_score"].to_numpy()
    assert np.all(scores[:-1] >= scores[1:])


from src.content_based import prepare_content


def test_prepare_content_combines_and_normalizes_metadata():
    cbf_df = pd.DataFrame({
        "movieId": [1],
        "title": ["Toy Story (1995)"],
        "genres": ["Animation|Children|Comedy"],
        "tag": ["Funny toys and friendship"]
    })

    original_df = cbf_df.copy(deep=True)

    result = prepare_content(cbf_df)

    assert result.loc[0, "title"] == "toy story"
    assert result.loc[0, "content"] == (
        "toy story animation children comedy funny toys and friendship"
    )

    # The original DataFrame must remain unchanged.
    pd.testing.assert_frame_equal(cbf_df, original_df)


from src.content_based import fit_tfidf


def test_fit_tfidf_returns_fitted_vectorizer_and_sparse_matrix():
    cbf_df = pd.DataFrame({
        "content": [
            "toy story animation adventure",
            "toy story friendship comedy",
            "dark knight action thriller",
            "dark knight crime drama"
        ]
    })

    vectorizer, tfidf_matrix = fit_tfidf(cbf_df)

    assert tfidf_matrix.shape[0] == len(cbf_df)
    assert tfidf_matrix.shape[1] > 0
    assert tfidf_matrix.nnz > 0

    # Confirm that the returned vectorizer is fitted.
    transformed = vectorizer.transform(["toy story animation"])
    assert transformed.shape[1] == tfidf_matrix.shape[1]
    assert transformed.nnz > 0
