import pandas as pd
from src.config import (RATINGS,MOVIES,TAGS,LINKS)
from src.config import (PROCESSED_DATA_DIR)
from src.text_utils import preprocess_text
from sklearn.model_selection import train_test_split

def load_data():
    # Load ratings, movies and tags CSV files
    ratings = pd.read_csv(RATINGS)
    movies = pd.read_csv(MOVIES)
    tags = pd.read_csv(TAGS)
    links = pd.read_csv(LINKS)
    # Return all three DataFrames
    return ratings,movies,tags,links

def validate_data(ratings, movies, tags,links):

    # Check ratings columns
    expected_col = ["userId","movieId","rating","timestamp"]
    if not set(expected_col).issubset(set(ratings.columns)):
        raise ValueError("Invalid ratings columns")

    # Check movies columns
    expected_col2 = ["movieId","title","genres"]
    if not set(expected_col2).issubset(set(movies.columns)):
            raise ValueError("Invalid ratings columns")

    # Check tags columns
    expected_col3 = ["userId","movieId","tag","timestamp"]
    if not set(expected_col3).issubset(set(tags.columns)):
            raise ValueError("Invalid ratings columns")

    # Check links columns
    expected_col4 = {"movieId", "imdbId", "tmdbId"}
    if not set(expected_col4).issubset(set(links.columns)):
        raise ValueError("Invalid columns in links dataset")

    print("All datasets validated successfully.")

def check_duplicates(ratings, movies, tags, links):
    print(ratings.duplicated().sum())
    print(movies.duplicated().sum())
    print(tags.duplicated().sum())
    print(links.duplicated().sum())

def check_missing_values(ratings, movies, tags,links):

    # Calculate missing values for each column
    missing_ratings = ratings.isnull().sum()
    missing_movies = movies.isnull().sum()
    missing_tags = tags.isnull().sum()
    missing_links = links.isnull().sum()

    # Print missing-value counts for all three datasets
    print("Missing_ratings:",missing_ratings)
    print("Missing_movies:",missing_movies)
    print("Missing_tags:",missing_tags)
    print("Missing values in links:",missing_links)

def check_rating_distribution(ratings):

    print(ratings["rating"].min())
    print(ratings["rating"].max())
    print(ratings["rating"].unique())

def check_data_types(ratings, movies, tags,links):

    # Print data types of all three DataFrames
    print(ratings.dtypes)
    print(movies.dtypes)
    print(tags.dtypes)
    print(links.dtypes)

def prepare_movie_metadata(movies, tags):
    tags_agg = (
    tags.groupby("movieId")["tag"]
    .agg(lambda x: " ".join(x.dropna().unique()))
    .reset_index()
    )
    cbf_df = movies.merge(
    tags_agg,
    on="movieId",
    how="left")

    cbf_df["tag"] = cbf_df["tag"].fillna("")
    cbf_df["Year"] = cbf_df["title"].str.extract(r"\((\d{4})\)").astype("Int64")
    cbf_df["genres"] = cbf_df["genres"].str.replace(
        "|", " ", regex=False)

    cbf_df["content"] = (
    cbf_df["title"] + " " +
    cbf_df["genres"] + " " +
    cbf_df["tag"])
    cbf_df["content"] = cbf_df["content"].apply(preprocess_text)
    return cbf_df

def type_conversion(ratings, movies, tags,links):

    # Convert ID columns to int32
    ratings["userId"] = ratings["userId"].astype("int32")
    ratings["movieId"] = ratings["movieId"].astype("int32")

    movies["movieId"] = movies["movieId"].astype("int32")

    tags["userId"] = tags["userId"].astype("int32")
    tags["movieId"] = tags["movieId"].astype("int32")

    # Convert ratings to float32
    ratings["rating"] = ratings["rating"].astype("float32")

    # Oprtimizing links file
    links["movieId"] = links["movieId"].astype("int32")
    links["imdbId"] = links["imdbId"].astype("int32")
    links["tmdbId"] = links["tmdbId"].astype("Int32")

    return ratings, movies, tags,links

def save_processed_data(ratings,movies,tags,links,cbf_df, train_ratings,validation_ratings,test_ratings):

    ratings.to_parquet(PROCESSED_DATA_DIR / "ratings.parquet",index=False)

    movies.to_parquet(PROCESSED_DATA_DIR / "movies.parquet",index=False)

    tags.to_parquet(PROCESSED_DATA_DIR / "tags.parquet",index=False)

    links.to_parquet(PROCESSED_DATA_DIR / "links.parquet",index=False)

    cbf_df.to_parquet(PROCESSED_DATA_DIR / "movie_metadata.parquet",index=False)

    train_ratings.to_parquet(PROCESSED_DATA_DIR / "train_ratings.parquet",index=False)

    validation_ratings.to_parquet(PROCESSED_DATA_DIR / "validation_ratings.parquet",index=False)

    test_ratings.to_parquet(PROCESSED_DATA_DIR / "test_ratings.parquet",index=False)

    print("Processed datasets saved successfully.")

def preprocess_data():
    ratings, movies, tags, links = load_data()
    validate_data(ratings,movies,tags,links)
    check_duplicates(ratings,movies,tags,links)
    check_missing_values(ratings,movies,tags,links)
    check_rating_distribution(ratings)
    check_data_types(ratings,movies,tags,links)
    ratings,movies,tags,links = type_conversion(ratings,movies,tags,links)
    cbf_df = prepare_movie_metadata(movies, tags)
    train_ratings, validation_ratings, test_ratings = split_ratings(ratings)
    save_processed_data(ratings,movies,tags,links,cbf_df,train_ratings,validation_ratings,test_ratings)
    return (ratings,movies,tags,links,cbf_df,train_ratings,validation_ratings,test_ratings)

def split_ratings(ratings):

    train_parts = []
    validation_parts = []
    test_parts = []

    for user_id, user_ratings in ratings.groupby("userId", sort=False):

        # Users with fewer than 4 ratings stay in training.
        if len(user_ratings) < 4:
            train_parts.append(user_ratings)
            continue

        # First split: 70% training, 30% temporary.
        user_train, user_temp = train_test_split(user_ratings,test_size=0.30,random_state=42)

        # Second split: divide temporary data equally.
        user_validation, user_test = train_test_split(user_temp,test_size=0.50,random_state=42)

        train_parts.append(user_train)
        validation_parts.append(user_validation)
        test_parts.append(user_test)

    train_ratings = pd.concat(train_parts, ignore_index=True)

    validation_ratings = pd.concat(validation_parts,ignore_index=True)

    test_ratings = pd.concat(test_parts,ignore_index=True)

    return train_ratings, validation_ratings, test_ratings

if __name__ == "__main__":

    ratings,movies,tags,links = load_data()

    train_ratings, validation_ratings, test_ratings = split_ratings(ratings)

    ratings, movies, tags, cbf_df,links,train_ratings,validation_ratings,test_ratings = preprocess_data()
