import numpy as np

from src.config import (RANDOM_STATE,RELEVANT_RATING_THRESHOLD,EVALUATION_K)

def select_evaluation_users(validation_ratings, sample_size=500):

    # Identify users having at least one relevant validation rating.
    validation_cf_pool = validation_ratings[validation_ratings["rating"] >= RELEVANT_RATING_THRESHOLD]

    evaluation_pool = np.sort(validation_cf_pool["userId"].unique())

    rng = np.random.default_rng(RANDOM_STATE)

    sample_size = min(sample_size, len(evaluation_pool))

    cf_eval_users = rng.choice(evaluation_pool,size=sample_size,replace=False)

    # Map evaluation user IDs to similarity-matrix row positions.
    cf_eval_row = {
        user_id: idx
        for idx, user_id in enumerate(cf_eval_users)
    }

    return cf_eval_users, cf_eval_row

def evaluate_recommendations(recommendations,validation_ratings):
    relevant_items = (
        validation_ratings[
            validation_ratings["rating"] >= RELEVANT_RATING_THRESHOLD
        ]
        .groupby("userId")["movieId"]
        .apply(set)
        .to_dict()
    )

    precision_scores = []
    recall_scores = []
    ndcg_scores = []

    for user_id, user_recommendations in recommendations.groupby("userId"):

        actual_items = relevant_items.get(user_id, set())

        if not actual_items:
            continue

        recommended_items = user_recommendations.sort_values("hybrid_score",ascending=False)["movieId"].head(EVALUATION_K).tolist()

        hits = [
            1 if movie_id in actual_items else 0
            for movie_id in recommended_items
        ]

        precision = sum(hits) / EVALUATION_K
        recall = sum(hits) / len(actual_items)

        discounts = np.log2(np.arange(2, len(hits) + 2))
        dcg = np.sum(np.array(hits) / discounts)

        ideal_hits = min(len(actual_items), EVALUATION_K)
        ideal_discounts = np.log2(np.arange(2, ideal_hits + 2))
        idcg = np.sum(1 / ideal_discounts)

        ndcg = dcg / idcg if idcg > 0 else 0

        precision_scores.append(precision)
        recall_scores.append(recall)
        ndcg_scores.append(ndcg)

    if not precision_scores:
        return {
            "Precision@10": 0.0,
            "Recall@10": 0.0,
            "NDCG@10": 0.0
        }

    return {
        "Precision@10": np.mean(precision_scores),
        "Recall@10": np.mean(recall_scores),
        "NDCG@10": np.mean(ndcg_scores)
    }
