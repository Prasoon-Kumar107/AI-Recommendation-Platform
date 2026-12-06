import numpy as np
import pandas as pd
import joblib

from scipy.sparse import load_npz,save_npz
from src.text_utils import preprocess_text
from src.config import PROCESSED_DATA_DIR,CBF_CANDIDATES,RELEVANT_RATING_THRESHOLD
from src.data_preprocessing import load_data,split_ratings
from src.collaborative_filtering import create_user_item_matrix
from src.evaluation import select_evaluation_users
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def prepare_content(cbf_df):

    # Make a copy of cbf_df
    cbf_df = cbf_df.copy()

    # Replace "|" separators in genres with spaces
    cbf_df["genres"] = cbf_df["genres"].str.replace("|", " ", regex=False)

    # Create combined content using
    cbf_df["content"] = (
        cbf_df["title"] + " " +
        cbf_df["genres"] + " " +
        cbf_df["tag"])

    # Apply preprocess_text() to combined content
    cbf_df["content"] = cbf_df["content"].apply(preprocess_text)

    # Apply preprocess_text() to title
    cbf_df["title"] = cbf_df["title"].apply(preprocess_text)

    return cbf_df

def create_tfidf_vectorizer():
    vectorizer = TfidfVectorizer(
        max_features=None,
        min_df=2,
        max_df=0.95,
        ngram_range=(1, 2),
        stop_words=None,
        norm="l2"
    )
    return vectorizer

def fit_tfidf(cbf_df):
    vectorizer = create_tfidf_vectorizer()

    tfidf_matrix = vectorizer.fit_transform(cbf_df["content"])

    return vectorizer, tfidf_matrix

def create_movie_mapping(cbf_df):
    cbf_movie_to_idx = {
                        movie_id: idx
                        for idx, movie_id in enumerate(cbf_df["movieId"])
                       }
    return cbf_movie_to_idx

def recommend(movie,cbf_df,tfidf_matrix,cbf_movie_to_idx,year=None):

    # Normalize input movie title
    movie = preprocess_text(movie)

    # Find movies matching the supplied title
    if year is not None:
        matched_movie = cbf_df[
            (cbf_df["title"] == movie) &
            (cbf_df["Year"] == year)
        ]
    else:
        matched_movie = cbf_df[
            cbf_df["title"] == movie
        ]

    # Handle no matches
    if matched_movie.empty:
        return "Movie not found."

    # Handle multiple matches
    if len(matched_movie) > 1:
        print("Multiple movies found. Please specify the release year.")
        return matched_movie[["movieId", "title", "Year"]]

    # Retrieve target movie ID and TF-IDF index
    movie_id = matched_movie["movieId"].iloc[0]
    movie_index = cbf_movie_to_idx[movie_id]

    # Calculate cosine similarity
    distances = cosine_similarity(tfidf_matrix[movie_index],tfidf_matrix).flatten()

    # Sort movies by similarity in descending order
    movie_list = sorted(enumerate(distances),reverse=True,key=lambda x: x[1])

    # Exclude target movie and select top 5
    movie_list = [
        (index, score)
        for index, score in movie_list
        if index != movie_index][:5]

    # Retrieve recommended movie indices
    recommended_indices = [i[0] for i in movie_list]

    # Retrieve recommended movies
    recommendations = cbf_df.iloc[recommended_indices][
        ["movieId", "title", "genres", "Year"]
    ].copy().reset_index(drop=True)

    # Add similarity scores
    recommendations["similarity_score"] = [
        i[1] for i in movie_list
    ]

    return recommendations

def recommend_user_cbf(user_id,train_ratings,cbf_df,tfidf_matrix,cbf_movie_to_idx,top_n=CBF_CANDIDATES):
    # Select positively rated movies from the user's training history
    liked_movies = train_ratings.loc[
        (train_ratings["userId"] == user_id) &
        (train_ratings["rating"] >= RELEVANT_RATING_THRESHOLD),
        "movieId"
    ].unique()

    # Return an empty DataFrame if no positively rated movies exist
    if len(liked_movies) == 0:
        return pd.DataFrame(columns=["movieId", "title", "genres", "similarity_score"])

    # Keep only liked movies available in the CBF catalog
    liked_indices = [
        cbf_movie_to_idx[movie_id]
        for movie_id in liked_movies
        if movie_id in cbf_movie_to_idx
    ]

    if len(liked_indices) == 0:
        return pd.DataFrame(columns=["movieId", "title", "genres", "similarity_score"])

    # Build the user profile from positively rated movie vectors
    user_profile = tfidf_matrix[liked_indices].mean(axis=0)
    user_profile = np.asarray(user_profile)

    # Calculate cosine similarity against the movie catalog
    similarity_scores = cosine_similarity(user_profile,tfidf_matrix).ravel()

    # Identify movies already watched by the user
    watched_movies = train_ratings.loc[train_ratings["userId"] == user_id,"movieId"].unique()

    # Exclude watched movies from recommendations
    watched_indices = [
        cbf_movie_to_idx[movie_id]
        for movie_id in watched_movies
        if movie_id in cbf_movie_to_idx
    ]

    similarity_scores[watched_indices] = -np.inf

    # Identify candidates with positive similarity scores
    candidate_indices = np.flatnonzero(similarity_scores > 0)

    if len(candidate_indices) == 0:
        return pd.DataFrame(columns=["movieId", "title", "genres", "similarity_score"])

    # Determine the number of recommendations
    n_recommendations = min(top_n, len(candidate_indices))

    # Select top candidates efficiently
    if len(candidate_indices) > n_recommendations:
        top_indices = candidate_indices[
            np.argpartition(
                similarity_scores[candidate_indices],
                -n_recommendations
            )[-n_recommendations:]
        ]
    else:
        top_indices = candidate_indices

    # Sort selected candidates by descending similarity
    top_indices = top_indices[np.argsort(similarity_scores[top_indices])[::-1]]

    # Build reverse mapping from TF-IDF index to movie ID
    movie_ids_by_idx = np.empty(
        len(cbf_movie_to_idx),
        dtype=np.int64
    )

    for movie_id, idx in cbf_movie_to_idx.items():
        movie_ids_by_idx[idx] = movie_id

    # Retrieve recommended MovieLens movie IDs
    top_movie_ids = movie_ids_by_idx[top_indices]

    # Retrieve movie metadata in recommendation order
    recommendations = (cbf_df.set_index("movieId").loc[top_movie_ids, ["title", "genres"]].reset_index())

    # Attach similarity scores
    recommendations["similarity_score"] = similarity_scores[top_indices]

    return recommendations

def save_tfidf_artifacts(vectorizer, tfidf_matrix):
    cbf_dir = PROCESSED_DATA_DIR / "cbf"
    cbf_dir.mkdir(parents=True, exist_ok=True)

    # Save the sparse TF-IDF matrix.
    save_npz(cbf_dir / "tfidf_matrix.npz",tfidf_matrix)

    # Save the fitted vectorizer.
    joblib.dump(vectorizer,cbf_dir / "tfidf_vectorizer.joblib")

    print("TF-IDF artifacts saved successfully.")
    print("Saved location:", cbf_dir)


def main():

    # Load processed datasets.
    train_ratings = pd.read_parquet(PROCESSED_DATA_DIR / "train_ratings.parquet")

    validation_ratings = pd.read_parquet(PROCESSED_DATA_DIR / "validation_ratings.parquet")

    cbf_df = pd.read_parquet(PROCESSED_DATA_DIR / "movie_metadata.parquet")

    # Prepare content and fit TF-IDF.
    cbf_df = prepare_content(cbf_df)

    vectorizer, tfidf_matrix = fit_tfidf(cbf_df)

    save_tfidf_artifacts(vectorizer, tfidf_matrix)

    # Select evaluation users.
    cf_eval_users, cf_eval_row = select_evaluation_users(validation_ratings=validation_ratings,sample_size=500)

    # Create movie ID-to-index mapping.
    cbf_movie_to_idx = create_movie_mapping(cbf_df)

    cbf_recommendations = []
    users_without_cbf = []

    # Generate CBF recommendations for evaluation users.
    for user_id in cf_eval_users:

        recommendations = recommend_user_cbf(
            user_id=user_id,
            train_ratings=train_ratings,
            cbf_df=cbf_df,
            tfidf_matrix=tfidf_matrix,
            cbf_movie_to_idx=cbf_movie_to_idx,
            top_n=CBF_CANDIDATES
        )

        if recommendations.empty:
            users_without_cbf.append(user_id)
            continue

        recommendations = recommendations.copy()
        recommendations["userId"] = user_id

        cbf_recommendations.append(recommendations)

    cbf_df_recommendations = (
        pd.concat(cbf_recommendations, ignore_index=True)
        if cbf_recommendations
        else pd.DataFrame(
            columns=[
                "movieId", "title", "genres",
                "similarity_score", "userId"
            ]
        )
    )

    # Save CBF recommendations.
    cbf_dir = PROCESSED_DATA_DIR / "cbf"
    cbf_dir.mkdir(parents=True, exist_ok=True)

    cbf_path = cbf_dir / "cbf_recommendations.parquet"

    cbf_df_recommendations.to_parquet(cbf_path,index=False)


if __name__ == "__main__":
    main()



