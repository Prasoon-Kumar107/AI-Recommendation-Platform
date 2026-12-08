import pytest
import numpy as np
import pandas as pd

from src.collaborative_filtering import (create_user_item_matrix,calculate_user_similarity,get_top_neighbors,predict_user_ratings,get_user_neighbors)


def test_create_user_item_matrix():

    train_ratings = pd.DataFrame({
        "userId": [1, 1, 2, 2, 3],
        "movieId": [101, 102, 101, 103, 102],
        "rating": [5.0, 3.0, 4.0, 2.0, 4.5]
    })

    (
        train_matrix,
        user_ids,
        user_to_idx,
        train_movie_ids,
        train_movie_to_idx
    ) = create_user_item_matrix(train_ratings)

    assert train_matrix.shape == (3, 3)

    assert user_ids.tolist() == [1, 2, 3]
    assert train_movie_ids.tolist() == [101, 102, 103]

    assert user_to_idx == {
        1: 0,
        2: 1,
        3: 2
    }

    assert train_movie_to_idx == {
        101: 0,
        102: 1,
        103: 2
    }

    expected_matrix = np.array([
        [5.0, 3.0, 0.0],
        [4.0, 0.0, 2.0],
        [0.0, 4.5, 0.0]
    ], dtype=np.float32)

    np.testing.assert_array_equal(
        train_matrix.toarray(),
        expected_matrix
    )

def test_calculate_user_similarity():

    from scipy.sparse import csr_matrix

    train_matrix = csr_matrix([
        [5.0, 4.0, 0.0],
        [5.0, 4.0, 0.0],
        [0.0, 0.0, 5.0]
    ], dtype=np.float32)

    user_to_idx = {
        1: 0,
        2: 1,
        3: 2
    }

    cf_eval_users = [1, 3]

    similarity_matrix = calculate_user_similarity(
        train_matrix,
        user_to_idx,
        cf_eval_users
    )

    assert similarity_matrix.shape == (2, 3)

    assert similarity_matrix[0, 0] == pytest.approx(1.0)
    assert similarity_matrix[0, 1] == pytest.approx(1.0)
    assert similarity_matrix[0, 2] == pytest.approx(0.0)

    assert similarity_matrix[1, 0] == pytest.approx(0.0)
    assert similarity_matrix[1, 1] == pytest.approx(0.0)
    assert similarity_matrix[1, 2] == pytest.approx(1.0)

def test_get_top_neighbors():

    cf_similarity_matrix = np.array([
        [1.0, 0.95, 0.80, 0.0, -0.2]
    ])

    cf_eval_users = [1]
    cf_eval_row = {1: 0}

    user_to_idx = {
        1: 0,
        2: 1,
        3: 2,
        4: 3,
        5: 4
    }

    user_neighbors = get_top_neighbors(
        cf_similarity_matrix,
        cf_eval_users,
        cf_eval_row,
        user_to_idx,
        top_k=4
    )

    neighbor_indices, neighbor_scores = user_neighbors[1]

    assert neighbor_indices.tolist() == [1, 2]
    assert neighbor_scores.tolist() == pytest.approx([0.95, 0.80])

    assert 0 not in neighbor_indices
    assert np.all(neighbor_scores > 0)

def test_predict_user_ratings():

    from scipy.sparse import csr_matrix

    train_matrix = csr_matrix([
        [5.0, 0.0, 0.0],
        [4.0, 5.0, 0.0],
        [2.0, 0.0, 3.0]
    ], dtype=np.float32)

    user_neighbors = {
        1: (
            np.array([1, 2]),
            np.array([0.5, 0.25])
        )
    }

    user_to_idx = {
        1: 0,
        2: 1,
        3: 2
    }

    train_movie_ids = np.array([101, 102, 103])

    recommendations = predict_user_ratings(
        user_neighbors=user_neighbors,
        train_matrix=train_matrix,
        cf_eval_users=[1],
        user_to_idx=user_to_idx,
        train_movie_ids=train_movie_ids,
        cf_candidates=10,
        lambda_reg=0.25
    )

    assert recommendations[1][0][0] == 102
    assert recommendations[1][0][1] == pytest.approx(10 / 3)

    assert recommendations[1][1][0] == 103
    assert recommendations[1][1][1] == pytest.approx(1.5)

    recommended_movie_ids = [
        movie_id for movie_id, score in recommendations[1]
    ]

    assert 101 not in recommended_movie_ids

def test_get_user_neighbors():

    from scipy.sparse import csr_matrix

    train_matrix = csr_matrix([
        [5.0, 4.0, 0.0],
        [5.0, 4.0, 0.0],
        [0.0, 0.0, 5.0],
        [5.0, 0.0, 0.0]
    ], dtype=np.float32)

    user_to_idx = {
        1: 0,
        2: 1,
        3: 2,
        4: 3
    }

    neighbor_indices, neighbor_scores = get_user_neighbors(
        user_id=1,
        train_matrix=train_matrix,
        user_to_idx=user_to_idx,
        top_k=3
    )

    assert neighbor_indices.tolist() == [1, 3]
    assert neighbor_scores.tolist() == pytest.approx([1.0, 5 / np.sqrt(41)])

    # Unknown users should return None.
    assert get_user_neighbors(
        user_id=999,
        train_matrix=train_matrix,
        user_to_idx=user_to_idx
    ) is None

def test_get_top_neighbors_when_top_k_exceeds_user_count():

    similarities = np.array([
        [1.0, 0.9, 0.8]
    ])

    user_neighbors = get_top_neighbors(
        similarities,
        cf_eval_users=[1],
        cf_eval_row={1: 0},
        user_to_idx={1: 0, 2: 1, 3: 2},
        top_k=50
    )

    neighbor_indices, neighbor_scores = user_neighbors[1]

    assert neighbor_indices.tolist() == [1, 2]
    assert neighbor_scores.tolist() == pytest.approx([0.9, 0.8])

def test_get_user_neighbors_when_top_k_exceeds_user_count():

    from scipy.sparse import csr_matrix

    train_matrix = csr_matrix([
        [5.0, 4.0, 0.0],
        [5.0, 4.0, 0.0],
        [5.0, 0.0, 0.0]
    ], dtype=np.float32)

    user_to_idx = {
        1: 0,
        2: 1,
        3: 2
    }

    neighbor_indices, neighbor_scores = get_user_neighbors(
        user_id=1,
        train_matrix=train_matrix,
        user_to_idx=user_to_idx,
        top_k=50
    )

    assert neighbor_indices.tolist() == [1, 2]
    assert neighbor_scores.tolist() == pytest.approx([
        1.0,
        5 / np.sqrt(41)
    ])
