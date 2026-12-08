import os
import requests
from dotenv import load_dotenv

load_dotenv(override=True)

api_key = os.getenv("OMDB_API_KEY")

print("API key loaded:", bool(api_key))

if not api_key:
    raise ValueError("OMDB_API_KEY not found in .env")

try:
    response = requests.get(
        "https://www.omdbapi.com/",
        params={
            "i": "tt0114709",
            "apikey": api_key
        },
        timeout=(10, 45)
    )
    response.raise_for_status()

    print("HTTP status:", response.status_code)

    data = response.json()

    print("API response:", data.get("Response"))
    print("Movie title:", data.get("Title"))
    print("Poster available:", data.get("Poster") not in [None, "N/A"])
    print("Error:", data.get("Error", "None"))

except requests.exceptions.RequestException as error:
    print("Connection error:", type(error).__name__)
    print("Details:", str(error))
