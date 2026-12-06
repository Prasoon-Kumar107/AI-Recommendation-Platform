import os
import requests
import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="AI Movie Recommender",
    page_icon="🎬",
    layout="wide"
)

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

def fetch_api_data(endpoint, params=None):
    response = requests.get(
        f"{API_URL}{endpoint}",
        params=params,
        timeout=120
    )

    response.raise_for_status()

    return response.json()

st.title("🎬 AI Movie Recommendation Platform")
st.write(
    "Discover movies recommended by our hybrid recommendation system."
)


def display_movie_cards(recommendations_df):

    """
    Display movie recommendations as poster-based cards.
    """

    movies_per_row = 5

    for start in range(0, len(recommendations_df), movies_per_row):

        batch = recommendations_df.iloc[
            start:start + movies_per_row
        ]

        columns = st.columns(movies_per_row)

        for column, (_, movie) in zip(columns, batch.iterrows()):

            with column:

                poster_url = movie.get("poster_url")

                if pd.notna(poster_url) and poster_url:
                    st.image(
                        poster_url,
                        use_container_width=True
                    )
                else:
                    st.info("Poster unavailable")

                st.caption(f"Rank #{movie['Rank']}")

                st.write(f"**{movie['title']}**")

                genres = movie.get("genres")

                if pd.notna(genres) and genres:
                    st.caption(genres)


recommendation_mode = st.radio(
    "Choose Recommendation Mode",
    [
        "Personalized Recommendations",
        "Similar Movies",
        "New User (Popular Movies)"
    ],
    horizontal=True
)

if recommendation_mode == "Personalized Recommendations":
    user_id = st.number_input(
        "Enter your MovieLens User ID",
        min_value=1,
        step=1
    )

elif recommendation_mode == "Similar Movies":
    movie_title = st.text_input("Enter a Movie Title")

    movie_year = st.number_input(
        "Release Year (Optional)",
        min_value=1870,
        max_value=2030,
        value=None,
        step=1,
        placeholder="Leave empty if unknown"
    )

# No input fields are needed for New User mode.


if (
    recommendation_mode == "Personalized Recommendations"
    and st.button("Get Recommendations")
):
    try:
        with st.spinner("Generating personalized recommendations..."):

            data = fetch_api_data(f"/recommendations/{int(user_id)}")

        recommendations = data.get("recommendations", [])
        recommendation_type = data.get("recommendation_type")

        if recommendations:

            # Identify which recommendation strategy was used.
            if recommendation_type == "popularity_fallback":
                st.info(
                    "You have fewer than 3 positive ratings. "
                    "Showing popular movies instead of personalized recommendations."
                )
                st.subheader("Popular Recommendations for Your User Profile")

            else:
                st.subheader(
                    f"Recommendations for User {int(user_id)}"
                )

            recommendations_df = pd.DataFrame(recommendations)

            recommendations_df.insert(
                0,
                "Rank",
                range(1, len(recommendations_df) + 1)
            )

            display_movie_cards(recommendations_df)

        else:
            st.warning(
                data.get(
                    "message",
                    "No recommendations available for this user."
                )
            )

    except requests.exceptions.ConnectionError:
        st.error(
            "Cannot connect to the recommendation API. "
            "Make sure the FastAPI server is running."
        )

    except requests.exceptions.Timeout:
        st.error("The recommendation API request timed out.")

    except requests.exceptions.HTTPError as error:
        st.error(f"API returned an HTTP error: {error}")

    except requests.exceptions.RequestException as error:
        st.error(f"Request failed: {error}")

elif recommendation_mode == "Similar Movies":

    if st.button("Find Similar Movies"):

        if not movie_title.strip():
            st.warning("Please enter a movie title.")

        else:
            try:
                params = {
                    "title": movie_title,
                    "year": int(movie_year) if movie_year else None
                }

                with st.spinner("Finding similar movies..."):

                    data = fetch_api_data("/similar-movies",params=params)

                recommendations = data.get("recommendations", [])

                if recommendations:
                    st.subheader(
                        f"Movies similar to {movie_title}"
                    )

                    recommendations_df = pd.DataFrame(
                        recommendations
                    )

                    recommendations_df.insert(
                        0,
                        "Rank",
                        range(1, len(recommendations_df) + 1)
                    )

                    display_movie_cards(recommendations_df)

                elif data.get("matching_movies"):
                    st.warning(
                        "Multiple movies found. Please specify a year."
                    )
                    st.dataframe(
                        pd.DataFrame(data["matching_movies"]),
                        hide_index=True,
                        use_container_width=True
                    )

                else:
                    st.warning(
                        data.get(
                            "message",
                            "No similar movies available."
                        )
                    )

            except requests.exceptions.HTTPError as error:
                if error.response.status_code == 404:
                    st.error("Movie not found. Check the title.")
                else:
                    st.error(f"API returned an HTTP error: {error}")

            except requests.exceptions.ConnectionError:
                st.error("Cannot connect to the recommendation API.")

            except requests.exceptions.Timeout:
                st.error("The recommendation API request timed out.")

            except requests.exceptions.RequestException as error:
                st.error(f"Request failed: {error}")

if (
    recommendation_mode == "New User (Popular Movies)"
    and st.button("Get Popular Movies")
):
    try:
        with st.spinner("Finding popular movies..."):

            data = fetch_api_data("/cold-start/new-user")

        recommendations = data.get("recommendations", [])

        if recommendations:
            st.subheader("Popular Movies for New Users")

            recommendations_df = pd.DataFrame(recommendations)
            recommendations_df.insert(
                0,
                "Rank",
                range(1, len(recommendations_df) + 1)
            )

            display_movie_cards(recommendations_df)

        else:
            st.warning(
                data.get("message", "No popular movies available.")
            )

    except requests.exceptions.ConnectionError:
        st.error("Cannot connect to the recommendation API.")

    except requests.exceptions.Timeout:
        st.error("The recommendation API request timed out.")

    except requests.exceptions.HTTPError as error:
        st.error(f"API returned an HTTP error: {error}")

    except requests.exceptions.RequestException as error:
        st.error(f"Request failed: {error}")

