# 🎬 AI Recommendation Platform

### An end-to-end movie recommendation system combining collaborative filtering, content-based filtering, and hybrid recommendation.

[![Python](https://img.shields.io/badge/Python-3.14-blue?logo=python)](https://www.python.org/)
[![Pandas](https://img.shields.io/badge/Data-Pandas-150458?logo=pandas)](https://pandas.pydata.org/)
[![Scikit-learn](https://img.shields.io/badge/ML-Scikit--learn-F7931E?logo=scikit-learn)](https://scikit-learn.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit)](https://streamlit.io/)
[![Docker](https://img.shields.io/badge/Deployment-Docker-2496ED?logo=docker)](https://www.docker.com/)
[![Pytest](https://img.shields.io/badge/Testing-pytest-0A9EDC?logo=pytest)](https://pytest.org/)

> **Recommend movies through multiple signals: what similar users enjoy, what matches a movie's content, and how both signals work together.**

**GitHub Repository:** [Prasoon-Kumar107/AI_Recommendation_Platform](https://github.com/Prasoon-Kumar107/AI-Recommendation-Platform)

---

# 🚀 Project Overview

A recommendation system should do more than return a list of popular movies. It should use available user preferences and movie characteristics to produce relevant recommendations, while still providing useful results when a user has little or no interaction history.

The **AI Recommendation Platform** is an end-to-end movie recommendation application built using the MovieLens 32M dataset. It implements three recommendation approaches:

- **Collaborative Filtering (CF):** Finds relationships between users based on their rating behaviour.
- **Content-Based Filtering (CBF):** Finds movies with similar metadata and textual content.
- **Hybrid Recommendation:** Combines collaborative and content-based candidate scores.

The project also includes recommendation evaluation, cold-start handling, similar-movie discovery, a FastAPI backend, a Streamlit dashboard, Docker-based local orchestration, and cloud deployment.

### What the platform provides

- Personalized hybrid movie recommendations for existing users.
- Popularity-based recommendations for new users.
- Popularity fallback for existing users with insufficient positive-rating history.
- Similar-movie discovery by title and optional release year.
- Movie poster enrichment through the OMDb service.
- Offline recommendation generation and lightweight online serving.
- Interactive dashboard connected to the API.

---

# 🎯 Problem Statement

Users face a large catalogue of movies and need help finding titles that match their interests.

A single recommendation strategy has limitations:

- Popularity-based recommendations do not adequately personalize results.
- Collaborative filtering depends on user interaction history and can struggle with new or low-activity users.
- Content-based filtering depends on the quality and coverage of item metadata.

This project addresses these limitations by combining collaborative and content-based signals, while using popularity-based recommendations as a fallback for cold-start scenarios.

The system supports three complementary recommendation paths:

```text
Existing user with sufficient history
                |
                v
       Hybrid Recommendations

Existing user with limited history
                |
                v
       Popularity Fallback

             New user
                |
                v
       Popularity Recommendations
```

---

# ✨ Key Features

## 1. Collaborative Filtering

Collaborative filtering uses user–movie rating interactions to identify users with similar preferences.

The implementation includes:

- User–item interaction matrix construction.
- Sparse matrix representation.
- Cosine similarity between users.
- Neighbour selection.
- Similarity-weighted rating prediction.
- Regularization in the prediction denominator.
- Exclusion of movies already rated by the target user.

The collaborative filtering workflow:

```text
Training Ratings
       |
       v
 User–Item Matrix
       |
       v
 User Similarity
       |
       v
 Nearest Neighbours
       |
       v
 Rating Prediction
       |
       v
 CF Recommendations
```

## 2. Content-Based Filtering

Content-based filtering uses movie metadata to identify titles with similar characteristics.

The content representation combines:

- Movie title
- Genres
- User-generated tags aggregated at movie level

Text is normalized before TF-IDF vectorization. The resulting sparse feature matrix is used with cosine similarity to identify similar movies and generate user-profile-based recommendations.

The workflow:

```text
Movie Metadata + Tags
          |
          v
   Content Preparation
          |
          v
     Text Cleaning
          |
          v
      TF-IDF
          |
          v
   Cosine Similarity
          |
          v
 CBF Recommendations
```

## 3. Hybrid Recommendation

The hybrid recommender combines candidates from collaborative and content-based filtering.

Its main steps are:

1. Generate CF and CBF recommendation candidates.
2. Merge the candidate sets using `userId` and `movieId`.
3. Fill missing component scores where a movie appears in only one candidate set.
4. Normalize CF and CBF scores independently for each user.
5. Calculate a weighted hybrid score.
6. Rank recommendations and retain the configured top results.

Conceptually:

\[
HybridScore = \alpha \cdot CF_{normalized}
+ (1-\alpha) \cdot CBF_{normalized}
\]

Here, \(\alpha\) is the configured hybrid weighting parameter.

This approach allows both user behaviour and movie content to contribute to the final ranking.

## 4. Recommendation Evaluation

The project evaluates recommendation quality using ranking metrics:

- **Precision@10:** Fraction of the top 10 recommendations that are relevant.
- **Recall@10:** Fraction of a user's relevant items recovered in the top 10.
- **NDCG@10:** Ranking-sensitive metric that gives more credit to relevant items appearing higher in the recommendation list.

The relevance threshold is configured in the project. Evaluation users are selected reproducibly using a fixed random state.

The evaluation workflow uses per-user rating splits and evaluates recommendations against held-out validation interactions.

> The repository's evaluation code reports ranking metrics. Final benchmark values should be generated from the current artifacts and code version before being quoted as model-performance claims.

## 5. Cold-Start Handling

The platform handles users with different levels of interaction history.

| User scenario | Recommendation strategy |
|---|---|
| New user | Popularity-based recommendations |
| Existing user with insufficient positive-rating history | Popularity fallback |
| Existing user with sufficient history | Precomputed hybrid recommendations |

Popularity ranking is calculated from the number of ratings received by each movie. Already-watched movies can be excluded when the relevant user history is available.

The lightweight deployment API uses a reduced user-statistics artifact and does not contain complete user histories. Consequently, watched-movie filtering is unavailable in its insufficient-history fallback.

## 6. Similar-Movie Discovery

The platform provides a similar-movie endpoint.

- Accepts a movie title.
- Supports an optional release year to disambiguate titles.
- Uses normalized title lookup.
- Retrieves precomputed similar-movie results.
- Returns movie metadata and similarity scores.

Precomputing similar-movie results reduces the work required at request time.

## 7. Movie Posters

The API enriches recommendation records with IMDb IDs and poster URLs using the OMDb service.

The OMDb API key is supplied through an environment variable and should never be committed to the repository.

## 8. Interactive Streamlit Dashboard

The dashboard provides three modes:

- Personalized Recommendations
- Similar Movies
- New User (Popular Movies)

It communicates with the FastAPI backend and displays recommendation results with available movie posters.

---

# 🏗️ System Architecture

The project separates offline recommendation computation from online serving.

## Offline recommendation pipeline

```mermaid
flowchart TD
    A[MovieLens Ratings, Movies, Tags and Links] --> B[Data Preprocessing]
    B --> C[Train / Validation / Test Split]
    C --> D[Collaborative Filtering]
    B --> E[Content Metadata Preparation]
    E --> F[TF-IDF Representation]
    D --> G[CF Candidate Recommendations]
    F --> H[CBF Candidate Recommendations]
    G --> I[Hybrid Candidate Generation]
    H --> I
    I --> J[Score Normalization and Weighted Ranking]
    J --> K[Evaluation]
    J --> L[Saved Recommendation Artifacts]
```

## Deployed application

```mermaid
flowchart LR
    U[User] --> S[Streamlit Dashboard]
    S -->|HTTP requests| A[Lightweight FastAPI]
    A --> R[Precomputed Recommendation Artifacts]
    A --> P[OMDb Poster Service]
    R --> A
    P --> A
    A --> S
```

The full recommendation pipeline is designed for offline processing. The lightweight deployment API serves precomputed artifacts to stay within the memory constraints of the free hosting environment.

---

# 🔄 End-to-End Workflow

```text
MovieLens Dataset
       |
       v
Data Loading and Validation
       |
       v
Data Type Conversion
       |
       v
Movie Metadata and Tag Preparation
       |
       v
Per-User Train / Validation / Test Split
       |
       +-------------------------+
       |                         |
       v                         v
Collaborative Filtering    Content-Based Filtering
       |                         |
       v                         v
CF Recommendations         CBF Recommendations
       |                         |
       +------------+------------+
                    |
                    v
          Hybrid Candidate Merge
                    |
                    v
          Score Normalization
                    |
                    v
           Weighted Hybrid Score
                    |
                    v
           Top-N Recommendations
                    |
                    v
           Offline Evaluation
                    |
                    v
        Saved Recommendation Artifacts
                    |
                    v
              FastAPI Service
                    |
                    v
           Streamlit Dashboard
```

---

# 📁 Project Structure

The main source and application layout is organized as follows:

```text
AI_Recommendation_Platform/
│
├── api/
│   ├── demo_main.py
│   └── main.py
│
│
├── dashboard/
│   └── app.py
│
│
├── data/
│   └── processed/
│       └── demo/
│           └── Lightweight deployment artifacts
│
│
├── models/
│     └── hybrid_recommendations.parquet
│
│
├── notebooks/
│     ├──reports/
│     │     └── recommendation_model_benchmarks.csv
│     ├── preprocessing.ipynb
│     └── recommend.ipynb
│
│
├── src/
│   ├── __init__.py
│   ├── cold_start.py
│   ├── collaborative_filtering.py
│   ├── config.py
│   ├── content_based.py
│   ├── data_preprocessing.py
│   ├── evaluation.py
│   ├── hybrid.py
│   ├── poster_service.py
│   ├── recommend.py
│   └── text_utils.py
│
│
├── tests/
│   ├── test_cold_start.py
│   ├── test_collaborative_filtering.py
│   ├── test_content_based.py
│   ├── test_evaluation.py
│   ├── test_hybrid.py
│   └── test_text_utils.py
│
│
├── .dockerignore
├── .gitignore
├── docker-compose.yml
├── Dockerfile
├── Dockerfile.demo
├── Dockerfile.streamlit
├── requirements.txt
├── requirements-dev.txt
└── README.md

```

The processed datasets and recommendation artifacts are required for the corresponding preprocessing, offline recommendation, and serving workflows. Check the repository for the available tracked data/artifacts before running each workflow.

---

# 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data manipulation | Pandas, NumPy |
| Sparse computation | SciPy |
| Machine learning utilities | Scikit-learn |
| Text representation | TF-IDF |
| Similarity | Cosine similarity |
| Data storage | Parquet |
| API | FastAPI |
| Dashboard | Streamlit |
| API communication | Requests |
| Testing | pytest |
| Containerization | Docker, Docker Compose |
| Deployment | Render |
| Movie metadata / posters | OMDb API |

---

# 🚀 Installation

## 1. Clone the repository

```bash
git clone https://github.com/Prasoon-Kumar107/AI-Recommendation-Platform
cd AI_Recommendation_Platform
```

## 2. Download Git LFS files, if required

The repository uses Git LFS for large files.

```bash
git lfs install
git lfs pull
```

If Git LFS is not installed, install it using the instructions at [git-lfs.com](https://git-lfs.com/).

## 3. Create a virtual environment

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
```

## 4. Install dependencies

For application dependencies:

```bash
python -m pip install -r requirements.txt
```

For development and testing dependencies:

```bash
python -m pip install -r requirements-dev.txt
```

The project was developed and tested with Python 3.14.3.

---

# ▶️ Running the Application Locally

## Option 1: Run with Docker Compose

Docker Compose starts the API and Streamlit dashboard together.

Make sure Docker Desktop is running and that the required local artifacts and environment configuration are available.

Create a `.env` file in the project root for the OMDb API key:

```text
OMDB_API_KEY=your_omdb_api_key
```

Do not commit `.env` or share the key publicly.

Build and start the services:

```bash
docker compose up -d --build
```

Check service status:

```bash
docker compose ps
```

Open the dashboard:

```text
http://localhost:8501
```

The API is available at:

```text
http://localhost:8000
```

Stop the services:

```bash
docker compose down
```

## Option 2: Run the full API and dashboard separately

The full API loads the full recommendation artifacts. Ensure those artifacts have been generated and are available before starting it.

Start FastAPI from the project root:

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

In a second terminal, activate the virtual environment and start Streamlit:

```bash
streamlit run dashboard/app.py
```

Dashboard:

```text
http://localhost:8501
```

If the dashboard is configured to use a different API address, set its `API_URL` environment variable accordingly.

---

# 🔌 API Endpoints

The lightweight deployed API exposes the following endpoints.

## `GET /`

Returns basic API information.

Example:

```json
{
  "message": "Movie Recommendation API is running.",
  "version": "1.0.0",
  "mode": "lightweight_demo"
}
```

## `GET /health`

Health-check endpoint.

Example:

```json
{
  "status": "healthy",
  "mode": "lightweight_demo"
}
```

## `GET /recommendations/{user_id}`

Returns recommendations for an existing MovieLens user.

Example:

```text
GET /recommendations/1073
```

The API checks the user's positive-rating history:

- Sufficient history: returns precomputed hybrid recommendations.
- Insufficient history: returns popularity-based fallback recommendations.
- Unknown user: returns a user-not-found message and an empty recommendation list.

## `GET /cold-start/new-user`

Returns popular movies for a new user.

Optional query parameter:

| Parameter | Description | Constraint |
|---|---|---|
| `top_n` | Number of popular movies to return | 1–50; default 10 |

Example:

```text
GET /cold-start/new-user?top_n=10
```

## `GET /similar-movies`

Returns precomputed similar movies for a supplied title.

Required query parameter: `title`

Optional query parameter: `year`

Example:

```text
GET /similar-movies?title=Toy%20Story&year=1995
```

If multiple movies match the supplied title, the API asks for a release year to disambiguate them. If no movie matches, it returns HTTP 404.

## Interactive API documentation

When running the API locally, open:

```text
http://127.0.0.1:8000/docs
```

---

# 🐳 Docker

The project includes separate Docker configurations for the full API, lightweight demo API, and Streamlit dashboard.

| File | Purpose |
|---|---|
| `Dockerfile` | Full recommendation API |
| `Dockerfile.demo` | Lightweight API for constrained deployment |
| `Dockerfile.streamlit` | Streamlit dashboard |
| `docker-compose.yml` | Local multi-service orchestration |

Build the lightweight API image:

```bash
docker build -f Dockerfile.demo -t movie-recommender-api .
```

Build the dashboard image:

```bash
docker build -f Dockerfile.streamlit -t movie-recommender-dashboard .
```

For the complete local application, Docker Compose is the recommended starting point.

---

# ☁️ Live Deployment on Render

The lightweight API and Streamlit dashboard are deployed as separate Render services.

## Live application

- **Streamlit Dashboard:** [https://movie-recommender-dashboard.onrender.com](https://movie-recommender-dashboard.onrender.com)
- **FastAPI Backend:** [https://ai-recommendation-platform.onrender.com](https://ai-recommendation-platform.onrender.com)

## Deployment architecture

```text
                    Render
                       |
          +------------+-------------+
          |                          |
          v                          v
 Streamlit Dashboard           Lightweight FastAPI
          |                          |
          +------ API Requests ------+
                       |
                       v
          Precomputed Demo Artifacts
```

## Service configuration

**API service**

- Docker runtime
- Dockerfile: `Dockerfile.demo`
- Health-check path: `/health`
- Uses the lightweight recommendation artifacts under `data/processed/demo/`
- Uses the `OMDB_API_KEY` environment variable for poster lookup

**Dashboard service**

- Docker runtime
- Dockerfile: `Dockerfile.streamlit`
- Uses `API_URL` to communicate with the deployed API

The dashboard's `API_URL` is configured to point to the deployed backend.

> **Deployment note:** Both services use Render's free instance tier. Free services can spin down after inactivity, so the first request after an idle period may take longer. The deployed API is the lightweight, precomputed-artifact version—not the full memory-intensive recommendation pipeline.

---

# 🧪 Automated Testing

The project includes a pytest suite covering the core recommendation logic.

Run all tests from the project root:

```bash
python -m pytest -v
```

## Test coverage by module

| Test module | Tests | Main coverage |
|---|---:|---|
| `test_text_utils.py` | 7 | Text normalization and missing inputs |
| `test_evaluation.py` | 7 | Evaluation-user selection and ranking metrics |
| `test_collaborative_filtering.py` | 7 | User–item matrix, similarity, neighbours and rating prediction |
| `test_content_based.py` | 6 | Content preparation, TF-IDF and user recommendations |
| `test_hybrid.py` | 6 | Candidate merging, normalization, weighted scores and ranking |
| `test_cold_start.py` | 2 | Popularity ranking and watched-movie exclusion |
| **Total** | **35** | **Core recommendation logic** |

## Latest verified test result

```text
35 passed in 7.81s
```

This result was obtained by running the complete test suite in one pytest session.

The tests cover core functions and selected edge cases. They should not be interpreted as exhaustive load, security, or production-integration testing.

---

# ⚙️ Recommendation Design Decisions

## Per-user rating split

Ratings are split independently for each user:

- 70% training
- 15% validation
- 15% test

Users with fewer than four ratings remain entirely in the training set, avoiding extremely small holdout partitions for those users.

## Relevant-item threshold

The evaluation configuration uses a rating threshold to identify relevant movies. This threshold is separate from the hybrid score used to rank recommendations.

## Score normalization

CF and CBF scores are normalized independently for each user before their weighted combination. This helps combine component scores that may have different numerical scales.

When a component has identical scores for a user, the implementation handles that case without dividing by zero.

## Offline computation and online serving

The full recommendation pipeline is computationally heavier than the deployed API needs to be.

The project therefore separates:

- Offline generation of recommendation and lookup artifacts.
- Lightweight online retrieval through FastAPI.

This makes the deployed application more practical under the memory constraints of free hosting.

---

# ⚠️ Current Limitations

The project is a portfolio-oriented recommendation application, not a fully managed production recommendation service.

## 1. Precomputed recommendations

The lightweight API serves precomputed recommendation artifacts. It does not retrain models or recalculate the complete hybrid recommendation pipeline for each request.

## 2. Limited user-history information in the demo API

The lightweight deployment uses reduced user statistics. It cannot filter the insufficient-history popularity fallback against the user's complete watched-movie history.

## 3. Cold-start recommendations

New users receive popularity-based recommendations. The current application does not implement preference-onboarding or session-based personalization for new users.

## 4. Static recommendation artifacts

Recommendations and similar-movie results need to be regenerated when the underlying data or recommendation configuration changes.

## 5. Free-tier hosting

Render free services may spin down after inactivity. This affects response latency on the first request after an idle period.

## 6. Evaluation scope

The current test suite validates core functions and selected edge cases. Further work could include larger offline experiments, temporal evaluation, online A/B testing, and monitoring of recommendation quality.

---

# 🧭 Future Improvements

Potential enhancements include:

- [ ] Add temporal recommendation evaluation.
- [ ] Compare hybrid recommendation weights systematically.
- [ ] Evaluate ranking quality across user-activity segments.
- [ ] Add recommendation diversity and catalogue-coverage metrics.
- [ ] Add popularity-bias analysis.
- [ ] Add automated artifact-generation validation.
- [ ] Add GitHub Actions for automated test execution.
- [ ] Add recommendation artifact versioning.
- [ ] Add API request logging and operational monitoring.
- [ ] Explore incremental updates to recommendation artifacts.
- [ ] Evaluate session-based or onboarding-based new-user personalization.

These are potential extensions, not claims about functionality already implemented.

---

# 🎓 What I Learned

This project provided practical experience across the recommender-system development lifecycle:

```text
Problem Understanding
        |
        v
Data Loading and Preprocessing
        |
        v
Exploratory Data Preparation
        |
        v
Collaborative Filtering
        |
        v
Content-Based Filtering
        |
        v
Hybrid Recommendation
        |
        v
Ranking and Evaluation
        |
        v
Cold-Start Handling
        |
        v
FastAPI Development
        |
        v
Streamlit Dashboard
        |
        v
Dockerization
        |
        v
Render Deployment
        |
        v
Automated Testing
```

The project helped me understand how recommendation algorithms can be combined, evaluated, exposed through an API, and presented through an interactive application.

---

# 👨‍💻 Author

**Prasoon Kumar**

B.Tech – Computer Science

Aspiring Data Scientist

- **GitHub:** [Prasoon-Kumar107](https://github.com/Prasoon-Kumar107)
- **LinkedIn:** [Prasoon Kumar](https://www.linkedin.com/in/prasoonkumar107/)

### Areas of Interest

- Data Science
- Machine Learning
- Recommendation Systems
- Natural Language Processing
- Applied Machine Learning

---

# ⭐ If You Find This Project Interesting

If this project demonstrates the kind of practical Data Science and recommendation-system work you value, consider giving the repository a ⭐.

Feedback and suggestions are welcome.

---

## 📌 Project Positioning

> **An end-to-end hybrid movie recommendation platform built with collaborative filtering, content-based filtering, ranking evaluation, cold-start strategies, FastAPI, Streamlit, Docker, and Render deployment.**