import numpy as np
import pandas as pd
import pytest

from src.evaluation import select_evaluation_users,evaluate_recommendations

def test_select_evaluation_users_only_selects_relevant_users():
    validation_ratings = pd.DataFrame({
        "userId": [1, 1, 2, 2, 3, 4],
        "movieId": [101, 102, 103, 104, 105, 106],
        "rating": [5.0, 3.0, 2.0, 4.0, 3.5, 5.0]
    })

    selected_users, user_row_mapping = select_evaluation_users(
        validation_ratings,
        sample_size=10
    )

    assert set(selected_users) == {1, 2, 4}
    assert set(user_row_mapping.keys()) == {1, 2, 4}


def test_select_evaluation_users_is_reproducible():
    validation_ratings = pd.DataFrame({
        "userId": [1, 2, 3, 4, 5],
        "movieId": [101, 102, 103, 104, 105],
        "rating": [5.0, 4.5, 4.0, 3.0, 2.0]
    })

    first_selection, _ = select_evaluation_users(
        validation_ratings,
        sample_size=2
    )

    second_selection, _ = select_evaluation_users(
        validation_ratings,
        sample_size=2
    )

    assert first_selection.tolist() == second_selection.tolist()


def test_select_evaluation_users_caps_sample_size():
    validation_ratings = pd.DataFrame({
        "userId": [1, 2, 3, 4],
        "movieId": [101, 102, 103, 104],
        "rating": [5.0, 4.5, 3.0, 2.0]
    })

    selected_users, user_row_mapping = select_evaluation_users(
        validation_ratings,
        sample_size=100
    )

    assert len(selected_users) == 2
    assert set(selected_users) == {1, 2}
    assert len(user_row_mapping) == 2

def test_evaluate_recommendations_calculates_metrics():

    recommendations = pd.DataFrame({
        "userId": [1, 1, 1, 1],
        "movieId": [101, 102, 103, 104],
        "hybrid_score": [0.95, 0.90, 0.85, 0.80]
    })

    validation_ratings = pd.DataFrame({
        "userId": [1, 1, 1],
        "movieId": [101, 103, 105],
        "rating": [5.0, 4.0, 3.0]
    })

    metrics = evaluate_recommendations(
        recommendations,
        validation_ratings
    )

    assert metrics["Precision@10"] == 0.2
    assert metrics["Recall@10"] == 1.0
    assert metrics["NDCG@10"] == pytest.approx(
        (1 + 1 / np.log2(4)) / (1 + 1 / np.log2(3))
    )

def test_evaluate_recommendations_sorts_by_hybrid_score():

    recommendations = pd.DataFrame({
        "userId": [1, 1, 1],
        "movieId": [103, 102, 101],
        "hybrid_score": [0.70, 0.90, 0.95]
    })

    validation_ratings = pd.DataFrame({
        "userId": [1, 1],
        "movieId": [101, 102],
        "rating": [5.0, 4.5]
    })

    metrics = evaluate_recommendations(
        recommendations,
        validation_ratings
    )

    assert metrics["Precision@10"] == 0.2
    assert metrics["Recall@10"] == 1.0

def test_evaluate_recommendations_skips_users_without_relevant_items():

    recommendations = pd.DataFrame({
        "userId": [1, 1, 2, 2],
        "movieId": [101, 102, 201, 202],
        "hybrid_score": [0.95, 0.90, 0.85, 0.80]
    })

    validation_ratings = pd.DataFrame({
        "userId": [1, 1, 2, 2],
        "movieId": [101, 102, 201, 202],
        "rating": [5.0, 4.5, 3.0, 2.0]
    })

    metrics = evaluate_recommendations(
        recommendations,
        validation_ratings
    )

    assert metrics["Precision@10"] == 0.2
    assert metrics["Recall@10"] == 1.0

def test_evaluate_recommendations_handles_no_evaluable_users():

    recommendations = pd.DataFrame({
        "userId": [1],
        "movieId": [101],
        "hybrid_score": [0.90]
    })

    validation_ratings = pd.DataFrame({
        "userId": [1],
        "movieId": [101],
        "rating": [3.0]
    })

    metrics = evaluate_recommendations(
        recommendations,
        validation_ratings
    )

    assert metrics == {
        "Precision@10": 0.0,
        "Recall@10": 0.0,
        "NDCG@10": 0.0
    }
