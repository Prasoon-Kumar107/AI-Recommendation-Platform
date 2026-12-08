import numpy as np
import pandas as pd

from scipy.sparse import save_npz, load_npz
from src.config import PROCESSED_DATA_DIR,CF_LAMBDA,CF_CANDIDATES,CF_TOP_K
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity
from src.config import PROCESSED_DATA_DIR
from src.data_preprocessing import load_data,split_ratings
from src.evaluation import select_evaluation_users

def create_user_item_matrix(train_ratings):

    # 1. Extract unique user IDs and movie IDs
    user_ids = np.sort(train_ratings["userId"].unique())
    train_movie_ids = np.sort(train_ratings["movieId"].unique())

    # 2. Create user and movie ID-to-index mappings.
    user_to_idx = {
        user_id: idx
        for idx, user_id in enumerate(user_ids)
    }

    train_movie_to_idx = {
                        movie_id: idx
                        for idx, movie_id in enumerate(train_movie_ids)
                        }

    # 3. Convert userId and movieId into matrix indices.
    row_indices = train_ratings["userId"].map(user_to_idx).to_numpy()

    col_indices = train_ratings["movieId"].map(train_movie_to_idx).to_numpy()

    rating_values = train_ratings["rating"].to_numpy(dtype=np.float32)

    # 4. Build a CSR matrix using the rating values.
    train_matrix = csr_matrix((rating_values, (row_indices, col_indices)),shape=(len(user_ids), len(train_movie_ids)),dtype=np.float32)

    # 5. Return the matrix and all mappings.
    return (train_matrix,user_ids,user_to_idx,train_movie_ids,train_movie_to_idx)

def calculate_user_similarity(train_matrix,user_to_idx,cf_eval_users):
    # 1. Convert evaluation user IDs into matrix row indices.
    cf_eval_indices = np.array([
    user_to_idx[user_id]
    for user_id in cf_eval_users])

    # 2. Calculate cosine similarity between evaluation users
    #    and all users in the training matrix.
    cf_similarity_matrix = cosine_similarity(train_matrix[cf_eval_indices],train_matrix,dense_output=True)

    # 3. Return the similarity matrix.
    return cf_similarity_matrix

def save_cf_artifacts(train_matrix, user_ids, train_movie_ids):
    cf_dir = PROCESSED_DATA_DIR / "cf"
    cf_dir.mkdir(parents=True, exist_ok=True)

    save_npz(cf_dir / "user_item_matrix.npz", train_matrix)
    np.save(cf_dir / "user_ids.npy", user_ids)
    np.save(cf_dir / "movie_ids.npy", train_movie_ids)

    print("Collaborative filtering artifacts saved successfully.")

def get_top_neighbors(cf_similarity_matrix,cf_eval_users,cf_eval_row,user_to_idx,top_k=CF_TOP_K):
    user_neighbors = {}

    for user_id in cf_eval_users:
        row_idx = cf_eval_row[user_id]

        similarities = cf_similarity_matrix[row_idx].copy()

        # Exclude the target user
        own_idx = user_to_idx[user_id]
        similarities[own_idx] = -np.inf

        # Find top K similar users
        effective_k = min(top_k, len(similarities))
        neighbor_indices = np.argpartition(similarities,-effective_k)[-effective_k:]

        # Sort neighbors by similarity
        neighbor_indices = neighbor_indices[np.argsort(similarities[neighbor_indices])[::-1]]

        neighbor_scores = similarities[neighbor_indices]

        # Keep only positively similar users
        positive_mask = neighbor_scores > 0

        user_neighbors[user_id] = (neighbor_indices[positive_mask],neighbor_scores[positive_mask])

    return user_neighbors

def predict_user_ratings(user_neighbors,train_matrix,cf_eval_users,user_to_idx,train_movie_ids,cf_candidates=CF_CANDIDATES,lambda_reg=CF_LAMBDA):
    cf_recommendations = {}

    for user_id in cf_eval_users:

        # Retrieve the user's selected neighbors
        neighbor_indices, neighbor_scores = user_neighbors[user_id]
        neighbor_matrix = train_matrix[neighbor_indices]

        # Calculate similarity-weighted rating sum
        weighted_sum = np.asarray(neighbor_matrix.T.dot(neighbor_scores)).ravel()

        # Calculate total similarity support for each movie
        rating_mask = (neighbor_matrix != 0).astype(np.float32)

        weight_sum = np.asarray(rating_mask.T.dot(neighbor_scores)).ravel()

        # Apply regularization
        movie_scores = weighted_sum / (lambda_reg + weight_sum)

        # Exclude movies already rated by the target user
        user_idx = user_to_idx[user_id]
        rated_movies = train_matrix[user_idx].indices
        movie_scores[rated_movies] = -np.inf

        # Identify movies with positive predicted scores
        candidate_indices = np.flatnonzero(movie_scores > 0)

        # Select the top 200 candidates efficiently
        if len(candidate_indices) > cf_candidates:
            top_indices = candidate_indices[
                np.argpartition(movie_scores[candidate_indices],-cf_candidates)[-cf_candidates:]]
        else:
            top_indices = candidate_indices

        # Sort selected candidates by descending score
        top_indices = top_indices[np.argsort(movie_scores[top_indices])[::-1]]

        # Store MovieLens movie IDs and predicted scores
        cf_recommendations[user_id] = [
            (int(train_movie_ids[idx]), float(movie_scores[idx]))
            for idx in top_indices]

    return cf_recommendations


def get_user_cf_recommendations(user_id,train_matrix,user_to_idx,train_movie_ids,cf_candidates=CF_CANDIDATES,lambda_reg=CF_LAMBDA):
    # 1. Calculate the target user's nearest neighbors.
    neighbors = get_user_neighbors(user_id,train_matrix,user_to_idx)

    # 2. Handle users who do not exist in the training matrix.
    if neighbors is None:
        return []

    # 3. Package neighbors in the dictionary format
    #    expected by the existing prediction function.
    user_neighbors = {
        user_id: neighbors
    }

    # 4. Generate recommendations using existing CF logic.
    recommendations = predict_user_ratings(
        user_neighbors=user_neighbors,
        train_matrix=train_matrix,
        cf_eval_users=[user_id],
        user_to_idx=user_to_idx,
        train_movie_ids=train_movie_ids,
        cf_candidates=cf_candidates,
        lambda_reg=lambda_reg
    )

    # 5. Return recommendations for the requested user.
    return recommendations.get(user_id, [])


def save_cf_recommendations(cf_recommendations):
    cf_dir = PROCESSED_DATA_DIR / "cf"
    cf_dir.mkdir(parents=True, exist_ok=True)

    records = []

    for user_id, recommendations in cf_recommendations.items():
        for movie_id, score in recommendations:
            records.append({
                "userId": user_id,
                "movieId": movie_id,
                "predicted_score": score
            })

    cf_df = pd.DataFrame(records)

    output_path = cf_dir / "cf_recommendations.parquet"
    cf_df.to_parquet(output_path, index=False)

    print("CF recommendations saved successfully.")
    print("Saved location:", output_path)

    return cf_df

def get_user_neighbors(user_id,train_matrix,user_to_idx,top_k=CF_TOP_K):

    # 1. Check whether the user exists in the training matrix.
    if user_id not in user_to_idx:
        return None

    # 2. Get the target user's matrix row.
    user_idx = user_to_idx[user_id]

    # 3. Calculate similarity against all training users.
    similarities = cosine_similarity(train_matrix[user_idx],train_matrix,dense_output=True).ravel()

    # 4. Exclude the target user.
    similarities[user_idx] = -np.inf

    # 5. Select the top K neighbors efficiently.
    effective_k = min(top_k, len(similarities))

    neighbor_indices = np.argpartition(similarities,-effective_k)[-effective_k:]

    # 6. Sort neighbors by descending similarity.
    neighbor_indices = neighbor_indices[np.argsort(similarities[neighbor_indices])[::-1]]

    neighbor_scores = similarities[neighbor_indices]

    # 7. Retain only positive-similarity neighbors.
    positive_mask = neighbor_scores > 0

    neighbor_indices = neighbor_indices[positive_mask]
    neighbor_scores = neighbor_scores[positive_mask]

    return neighbor_indices, neighbor_scores

def main():

    ratings, movies, tags, links = load_data()

    train_ratings, validation_ratings, test_ratings = split_ratings(ratings)

    validation_ratings = pd.read_parquet(
        PROCESSED_DATA_DIR / "validation_ratings.parquet"
    )

    train_matrix, user_ids, user_to_idx, train_movie_ids, train_movie_to_idx = (create_user_item_matrix(train_ratings))

    cf_eval_users, cf_eval_row = select_evaluation_users(validation_ratings=validation_ratings,sample_size=500)

    cf_similarity_matrix = calculate_user_similarity(train_matrix, user_to_idx, cf_eval_users)

    user_neighbors = get_top_neighbors(
        cf_similarity_matrix,
        cf_eval_users,
        cf_eval_row,
        user_to_idx,
        top_k=CF_TOP_K
    )

    cf_recommendations = predict_user_ratings(
        user_neighbors=user_neighbors,
        train_matrix=train_matrix,
        cf_eval_users=cf_eval_users,
        user_to_idx=user_to_idx,
        train_movie_ids=train_movie_ids,
        cf_candidates=CF_CANDIDATES,
        lambda_reg=CF_LAMBDA
    )

    save_cf_recommendations(cf_recommendations)

if __name__ == "__main__":

    main()



