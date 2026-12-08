import numpy as np
import pandas as pd

from unittest.mock import patch
from src.hybrid import (generate_hybrid_candidates,normalize_hybrid_scores,select_top_recommendations,recommend_hybrid_for_user,calculate_hybrid_scores)
from src.config import TOP_N_RECOMMENDATIONS,HYBRID_ALPHA

def test_generate_hybrid_candidates_merges_cf_and_cbf():
    cf_recommendations = pd.DataFrame({
        "userId": [1, 1],
        "movieId": [101, 102],
        "predicted_score": [4.5, 3.5]
    })

    cbf_recommendations = pd.DataFrame({
        "userId": [1, 1],
        "movieId": [102, 103],
        "similarity_score": [0.9, 0.7]
    })

    result = generate_hybrid_candidates(
        cf_recommendations,
        cbf_recommendations
    )

    result = result.sort_values("movieId").reset_index(drop=True)

    assert result["movieId"].tolist() == [101, 102, 103]

    assert result.loc[0, "cf_score"] == 4.5
    assert result.loc[0, "cbf_score"] == 0.0

    assert result.loc[1, "cf_score"] == 3.5
    assert result.loc[1, "cbf_score"] == 0.9

    assert result.loc[2, "cf_score"] == 0.0
    assert result.loc[2, "cbf_score"] == 0.7

def test_normalize_hybrid_scores_scales_each_user_independently():
    hybrid_candidates = pd.DataFrame({
        "userId": [1, 1, 2, 2],
        "movieId": [101, 102, 201, 202],
        "cf_score": [2.0, 4.0, 10.0, 20.0],
        "cbf_score": [0.2, 0.8, 0.4, 0.6]
    })

    result = normalize_hybrid_scores(hybrid_candidates)

    user_1 = result[result["userId"] == 1].sort_values("movieId")
    user_2 = result[result["userId"] == 2].sort_values("movieId")

    assert user_1["cf_normalized"].tolist() == [0.0, 1.0]
    assert user_2["cf_normalized"].tolist() == [0.0, 1.0]

    assert np.allclose(user_1["cbf_normalized"], [0.0, 1.0])
    assert np.allclose(user_2["cbf_normalized"], [0.0, 1.0])

    assert result["cf_normalized"].between(0, 1).all()
    assert result["cbf_normalized"].between(0, 1).all()


def test_normalize_hybrid_scores_handles_identical_scores():
    hybrid_candidates = pd.DataFrame({
        "userId": [1, 1, 1],
        "movieId": [101, 102, 103],
        "cf_score": [5.0, 5.0, 5.0],
        "cbf_score": [0.8, 0.8, 0.8]
    })

    result = normalize_hybrid_scores(hybrid_candidates)

    assert result["cf_normalized"].tolist() == [0.0, 0.0, 0.0]
    assert result["cbf_normalized"].tolist() == [0.0, 0.0, 0.0]

def test_calculate_hybrid_scores_applies_weighted_average():
    normalized_candidates = pd.DataFrame({
        "userId": [1, 1],
        "movieId": [101, 102],
        "cf_score": [4.0, 2.0],
        "cbf_score": [0.8, 0.4],
        "cf_normalized": [1.0, 0.5],
        "cbf_normalized": [0.0, 1.0]
    })

    result = calculate_hybrid_scores(normalized_candidates)

    expected_scores = [
        HYBRID_ALPHA * 1.0 + (1 - HYBRID_ALPHA) * 0.0,
        HYBRID_ALPHA * 0.5 + (1 - HYBRID_ALPHA) * 1.0
    ]

    assert np.allclose(result["hybrid_score"], expected_scores)

def test_select_top_recommendations_limits_and_ranks_each_user():
    rows = []

    for user_id in [1, 2]:
        for movie_id in range(1, TOP_N_RECOMMENDATIONS + 3):
            rows.append({
                "userId": user_id,
                "movieId": movie_id,
                "cf_score": 1.0,
                "cbf_score": 0.5,
                "cf_normalized": 0.5,
                "cbf_normalized": 0.5,
                "hybrid_score": float(movie_id)
            })

    hybrid_scores = pd.DataFrame(rows)

    result = select_top_recommendations(hybrid_scores)

    counts = result.groupby("userId").size()

    assert (counts <= TOP_N_RECOMMENDATIONS).all()
    assert set(result["userId"]) == {1, 2}

    for _, user_results in result.groupby("userId"):
        scores = user_results["hybrid_score"].tolist()
        assert scores == sorted(scores, reverse=True)

def test_recommend_hybrid_for_user_handles_no_candidates():
    empty_cf = []
    empty_cbf = pd.DataFrame(
        columns=["movieId", "title", "genres", "similarity_score"]
    )

    with (
        patch(
            "src.hybrid.get_user_cf_recommendations",
            return_value=empty_cf
        ),
        patch(
            "src.hybrid.recommend_user_cbf",
            return_value=empty_cbf
        )
    ):
        result = recommend_hybrid_for_user(
            user_id=1,
            train_matrix=None,
            user_to_idx={},
            train_movie_ids=np.array([]),
            train_ratings=pd.DataFrame(),
            cbf_df=pd.DataFrame(),
            tfidf_matrix=None,
            cbf_movie_to_idx={}
        )

    assert result.empty
    assert result.columns.tolist() == [
        "userId", "movieId", "cf_score", "cbf_score",
        "cf_normalized", "cbf_normalized", "hybrid_score"
    ]


