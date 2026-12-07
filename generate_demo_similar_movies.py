import re
import string
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import load_npz
from sklearn.metrics.pairwise import cosine_similarity

from src.content_based import prepare_content, create_movie_mapping


BASE_DIR = Path(__file__).resolve().parent
PROCESSED_DATA_DIR = BASE_DIR / "data" / "processed"
DEMO_DATA_DIR = PROCESSED_DATA_DIR / "demo"

TFIDF_PATH = PROCESSED_DATA_DIR / "cbf" / "tfidf_matrix.npz"
METADATA_PATH = PROCESSED_DATA_DIR / "movie_metadata.parquet"

OUTPUT_PATH = DEMO_DATA_DIR / "demo_similar_movies.parquet"

BATCH_SIZE = 128
TOP_N = 5


def load_similarity_sources():
    print("Loading movie metadata...")
    movie_metadata = pd.read_parquet(METADATA_PATH)

    print("Preparing movie content...")
    cbf_df = prepare_content(movie_metadata)

    print("Loading TF-IDF matrix...")
    tfidf_matrix = load_npz(TFIDF_PATH)

    if len(cbf_df) != tfidf_matrix.shape[0]:
        raise ValueError(
            "Movie metadata and TF-IDF matrix row counts do not match."
        )

    cbf_movie_to_idx = create_movie_mapping(cbf_df)

    return cbf_df, tfidf_matrix, cbf_movie_to_idx


def generate_similar_movies(cbf_df, tfidf_matrix, cbf_movie_to_idx):
    movie_ids = cbf_df["movieId"].to_numpy()

    results = []

    total_movies = len(movie_ids)

    print("\nCalculating similar movies...")

    for start in range(0, total_movies, BATCH_SIZE):
        end = min(start + BATCH_SIZE, total_movies)

        batch_matrix = tfidf_matrix[start:end]

        similarity_matrix = cosine_similarity(
            batch_matrix,
            tfidf_matrix
        )

        for batch_idx in range(end - start):
            movie_idx = start + batch_idx
            similarity_scores = similarity_matrix[batch_idx]

            # Exclude the input movie itself.
            similarity_scores[movie_idx] = -1

            # Identify the five highest similarity scores.
            candidate_indices = np.argpartition(
                similarity_scores,
                -TOP_N
            )[-TOP_N:]

            # Sort selected candidates by similarity.
            candidate_indices = candidate_indices[
                np.argsort(
                    similarity_scores[candidate_indices]
                )[::-1]
            ]

            for rank, similar_idx in enumerate(
                candidate_indices,
                start=1
            ):
                results.append({
                    "movieId": movie_ids[movie_idx],
                    "similar_movieId": movie_ids[similar_idx],
                    "similarity_score": float(
                        similarity_scores[similar_idx]
                    ),
                    "rank": rank
                })

        if end % 5000 == 0 or end == total_movies:
            print(f"Processed {end:,} / {total_movies:,} movies")

    return pd.DataFrame(results)

def prepare_demo_movie_lookup(cbf_df):
    """Prepare compact movie metadata for Similar Movies API."""

    movie_lookup = cbf_df[
        ["movieId", "title", "genres", "Year"]
    ].copy()

    def normalize_title(text):
        if pd.isna(text):
            return ""

        text = text.lower()
        text = re.sub(r"\(\d{4}\)", "", text)
        text = text.translate(
            str.maketrans(" ", " ", string.punctuation)
        )
        text = re.sub(r"\s+", " ", text).strip()

        return text

    movie_lookup["normalized_title"] = (
        movie_lookup["title"].apply(normalize_title)
    )

    return movie_lookup[
        [
            "movieId",
            "title",
            "normalized_title",
            "genres",
            "Year"
        ]
    ]


def main():
    DEMO_DATA_DIR.mkdir(parents=True, exist_ok=True)

    cbf_df, tfidf_matrix, cbf_movie_to_idx = (
        load_similarity_sources()
    )

    similar_movies = generate_similar_movies(
        cbf_df,
        tfidf_matrix,
        cbf_movie_to_idx
    )

    similar_movies.to_parquet(
        OUTPUT_PATH,
        index=False
    )

    print("\nSimilarity artifact generated successfully.")
    print("Shape:", similar_movies.shape)
    print("Saved to:", OUTPUT_PATH)

    movie_lookup = prepare_demo_movie_lookup(cbf_df)

    movie_lookup.to_parquet(
        DEMO_DATA_DIR / "demo_movie_lookup.parquet",
        index=False)

    print("Movie lookup artifact saved successfully.")
    print("Movie lookup shape:", movie_lookup.shape)


if __name__ == "__main__":
    main()
