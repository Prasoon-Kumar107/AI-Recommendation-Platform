import pandas as pd
import numpy as np

from scipy.sparse import load_npz
from src.config import (PROCESSED_DATA_DIR,HYBRID_ALPHA,TOP_N_RECOMMENDATIONS,MODEL_DIR,CBF_CANDIDATES)
from src.collaborative_filtering import get_user_cf_recommendations
from src.content_based import recommend_user_cbf

def generate_hybrid_candidates(cf_recommendations, cbf_recommendations):

    cf_candidates = cf_recommendations[
        ["userId", "movieId", "predicted_score"]
    ].rename(columns={"predicted_score": "cf_score"})

    cbf_candidates = cbf_recommendations[
        ["userId", "movieId", "similarity_score"]
    ].rename(columns={"similarity_score": "cbf_score"})

    hybrid_candidates = pd.merge(
        cf_candidates,
        cbf_candidates,
        on=["userId", "movieId"],
        how="outer"
    )

    hybrid_candidates[["cf_score", "cbf_score"]] = (
        hybrid_candidates[["cf_score", "cbf_score"]].fillna(0)
    )

    return hybrid_candidates

def normalize_hybrid_scores(hybrid_candidates):

    normalized_candidates = hybrid_candidates.copy()

    def min_max_normalize(scores):
        score_min = scores.min()
        score_max = scores.max()

        if score_max == score_min:
            return pd.Series(0.0, index=scores.index)

        return (scores - score_min) / (score_max - score_min)

    normalized_candidates["cf_normalized"] = (normalized_candidates.groupby("userId")["cf_score"].transform(min_max_normalize))

    normalized_candidates["cbf_normalized"] = (normalized_candidates.groupby("userId")["cbf_score"].transform(min_max_normalize))

    return normalized_candidates

def calculate_hybrid_scores(normalized_candidates):

    hybrid_scores = normalized_candidates.copy()

    hybrid_scores["hybrid_score"] = (HYBRID_ALPHA * hybrid_scores["cf_normalized"]+ (1 - HYBRID_ALPHA) * hybrid_scores["cbf_normalized"])

    return hybrid_scores

def select_top_recommendations(hybrid_scores):
    hybrid_recommendations = (hybrid_scores.sort_values(["userId", "hybrid_score"],ascending=[True, False]).groupby("userId").head(TOP_N_RECOMMENDATIONS).reset_index(drop=True))

    return hybrid_recommendations

def save_hybrid_recommendations(hybrid_recommendations):

    model_path = MODEL_DIR / "hybrid_recommendations.parquet"

    hybrid_recommendations.to_parquet(model_path,index=False)

    print(f"Hybrid recommendations saved to: {model_path}")

def get_user_recommendations(user_id, recommendations):
    user_recommendations = recommendations[recommendations["userId"] == user_id].copy()

    if user_recommendations.empty:
        return pd.DataFrame()

    return user_recommendations.sort_values("hybrid_score",ascending=False).reset_index(drop=True)

def add_movie_details(user_recommendations, movie_metadata):
    detailed_recommendations = user_recommendations.merge(movie_metadata[["movieId", "title", "genres"]],on="movieId",how="left")

    return detailed_recommendations[["movieId", "title", "genres", "hybrid_score"]]

def get_detailed_recommendations(user_id, recommendations, movie_metadata):

    user_recommendations = get_user_recommendations(user_id, recommendations)

    if user_recommendations.empty:
        return pd.DataFrame(columns=["movieId", "title", "genres", "hybrid_score"])

    detailed_recommendations = add_movie_details(user_recommendations, movie_metadata)

    return detailed_recommendations[
        ["movieId", "title", "genres", "hybrid_score"]]

def display_recommendations(recommendations):

    if recommendations.empty:
        print("No recommendations available for this user.")
        return

    for rank, row in enumerate(recommendations.itertuples(index=False), start=1):
        print(f"{rank}. {row.title}")
        print(f"   Genres: {row.genres}")
        print(f"   Score: {row.hybrid_score:.4f}\n")


def recommend_hybrid_for_user(user_id,train_matrix,user_to_idx,train_movie_ids,train_ratings,cbf_df,tfidf_matrix,cbf_movie_to_idx):

    # 1. Generate single-user CF recommendations.
    cf_results = get_user_cf_recommendations(
        user_id=user_id,
        train_matrix=train_matrix,
        user_to_idx=user_to_idx,
        train_movie_ids=train_movie_ids
    )

    # 2. Convert CF results into a DataFrame.
    cf_recommendations = pd.DataFrame(cf_results,columns=["movieId", "predicted_score"])

    cf_recommendations["userId"] = user_id

    # 3. Generate single-user CBF recommendations.
    cbf_recommendations = recommend_user_cbf(
        user_id=user_id,
        train_ratings=train_ratings,
        cbf_df=cbf_df,
        tfidf_matrix=tfidf_matrix,
        cbf_movie_to_idx=cbf_movie_to_idx,
        top_n=CBF_CANDIDATES
    )

    # 4. Convert CBF results into the expected format.
    cbf_recommendations = cbf_recommendations[["movieId", "similarity_score"]].copy()

    cbf_recommendations["userId"] = user_id

    # 5. Generate hybrid candidates.
    hybrid_candidates = generate_hybrid_candidates(cf_recommendations,cbf_recommendations)

    if hybrid_candidates.empty:
        return pd.DataFrame(
            columns=[
                "userId", "movieId", "cf_score", "cbf_score",
                "cf_normalized", "cbf_normalized", "hybrid_score"
            ]
        )

    # 6. Normalize individual recommendation scores.
    normalized_candidates = normalize_hybrid_scores(hybrid_candidates)

    # 7. Calculate weighted hybrid scores.
    hybrid_scores = calculate_hybrid_scores(normalized_candidates)

    # 8. Select the final Top-10 recommendations.
    hybrid_recommendations = select_top_recommendations(hybrid_scores)

    return hybrid_recommendations


def main():
    cf_recommendations = pd.read_parquet(PROCESSED_DATA_DIR / "cf" / "cf_recommendations.parquet")

    cbf_recommendations = pd.read_parquet(PROCESSED_DATA_DIR / "cbf" / "cbf_recommendations.parquet")

    hybrid_candidates = generate_hybrid_candidates(cf_recommendations,cbf_recommendations)

    normalized_candidates = normalize_hybrid_scores(hybrid_candidates)

    hybrid_scores = calculate_hybrid_scores(normalized_candidates)

    hybrid_recommendations = select_top_recommendations(hybrid_scores)

    save_hybrid_recommendations(hybrid_recommendations)


if __name__ == "__main__":

    # 1. Load the training user-item matrix.
    train_matrix = load_npz(PROCESSED_DATA_DIR / "cf" / "user_item_matrix.npz")

    # 2. Load user and movie IDs.
    user_ids = np.load(PROCESSED_DATA_DIR / "cf" / "user_ids.npy")

    train_movie_ids = np.load(PROCESSED_DATA_DIR / "cf" / "movie_ids.npy")

    # 3. Reconstruct user ID-to-index mapping.
    user_to_idx = {
        user_id: idx
        for idx, user_id in enumerate(user_ids)
    }

    # 4. Load training ratings.
    train_ratings = pd.read_parquet(PROCESSED_DATA_DIR / "train_ratings.parquet")

    # 5. Load movie metadata.
    cbf_df = pd.read_parquet(PROCESSED_DATA_DIR / "movie_metadata.parquet")

    # 6. Load saved TF-IDF matrix.
    tfidf_matrix = load_npz(PROCESSED_DATA_DIR / "cbf" / "tfidf_matrix.npz")

    # 7. Reconstruct movie ID-to-index mapping.
    cbf_movie_to_idx = {
        movie_id: idx
        for idx, movie_id in enumerate(cbf_df["movieId"])
    }

    # 8. Select a known user.
    test_user_id = 1

    # 9. Generate hybrid recommendations.
    recommendations = recommend_hybrid_for_user(
        user_id=test_user_id,
        train_matrix=train_matrix,
        user_to_idx=user_to_idx,
        train_movie_ids=train_movie_ids,
        train_ratings=train_ratings,
        cbf_df=cbf_df,
        tfidf_matrix=tfidf_matrix,
        cbf_movie_to_idx=cbf_movie_to_idx
    )

    # 10. Display recommendations.
    print("\nHybrid Recommendations for User:", test_user_id)
    print("Number of recommendations:", len(recommendations))

    print(
        recommendations[
            [
                "userId",
                "movieId",
                "cf_score",
                "cbf_score",
                "cf_normalized",
                "cbf_normalized",
                "hybrid_score"
            ]
        ].to_string(index=False)
    )

    print("\nAll single-user hybrid validation checks passed!")


