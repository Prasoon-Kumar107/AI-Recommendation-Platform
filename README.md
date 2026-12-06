# AI Recommendation Platform

A hybrid movie recommendation system built using the MovieLens 32M dataset.

## Project Overview

This project combines collaborative filtering and content-based filtering
to generate personalized movie recommendations.

## Tech Stack

- Python
- Pandas, NumPy, SciPy
- Scikit-learn
- FastAPI
- Streamlit
- Docker
- Git LFS

## Project Structure

- `api/` — FastAPI application
- `dashboard/` — Streamlit dashboard
- `src/` — Recommendation algorithms and supporting modules
- `data/processed/` — Processed datasets and recommendation artifacts
- `models/` — Hybrid recommendation outputs
- `notebooks/` — Experimentation and evaluation

## Recommendation Approaches

- Collaborative Filtering
- Content-Based Filtering
- Hybrid Recommendation

## Running Locally

Start the application using Docker Compose:

```bash
docker compose up -d