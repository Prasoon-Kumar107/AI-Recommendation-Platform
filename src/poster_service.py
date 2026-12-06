import os
from dotenv import load_dotenv
import requests
from functools import lru_cache

load_dotenv()

OMDB_API_KEY = os.getenv("OMDB_API_KEY")

OMDB_URL = "https://www.omdbapi.com/"


@lru_cache(maxsize=1000)
def get_movie_poster(imdb_id):
    """
    Fetch a movie poster URL from OMDb using its IMDb ID.
    """

    if not imdb_id:
        return None

    imdb_id = str(imdb_id).strip()

    if not imdb_id.startswith("tt"):
        imdb_id = f"tt{imdb_id.zfill(7)}"

    params = {
        "i": imdb_id,
        "apikey": OMDB_API_KEY
    }

    try:
        response = requests.get(
            OMDB_URL,
            params=params,
            timeout=10
        )

        response.raise_for_status()
        data = response.json()

        if data.get("Response") == "True":
            poster_url = data.get("Poster")

            if poster_url and poster_url != "N/A":
                return poster_url

        return None

    except requests.RequestException:
        return None

