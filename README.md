# Spotify Data Analysis

> **The Manhattan Project · Data Science & EDA Portfolio — EDA Project 1**

Exploratory data analysis across **3,500 Spotify tracks (2012–2026)** spanning 8 genres, uncovering audio physics correlations, decade track-duration compression, explicit-track popularity differences, and hit-tier drivers.

## Verified Key Findings & Metrics

| Metric | Value |
|---|---|
| Rows | `3500` |
| Columns | `18` |
| Missing Values | `0` |
| Mean Popularity | `64.13` |
| Median Streams Millions | `19.46` |
| Top Genre By Popularity | `Hip-Hop` |
| Top Genre Popularity | `70.666` |
| Explicit Mean Popularity | `68.92` |
| Clean Mean Popularity | `62.08` |
| Explicit Welch T | `13.723` |
| Explicit Welch P | `3.59e-41` |
| Genre Anova F | `193.31` |
| Genre Anova P | `7.21e-243` |
| Corr Energy Loudness | `0.8433` |
| Corr Acoustic Energy | `-0.5889` |
| Corr Danceability Popularity | `0.3034` |
| Duration 2012 Min | `3.526` |
| Duration 2026 Min | `3.071` |

## Visualizations

![Spotify Genre Audio Profile](outputs/spotify_genre_audio_profile.png)

![Spotify Correlation Drivers](outputs/spotify_correlation_drivers.png)

![Spotify Popularity Trends](outputs/spotify_popularity_trends.png)

## Project Structure

```text
├── data/spotify_tracks.csv
├── notebooks/spotify_tracks_eda.ipynb
├── outputs/
│   ├── audio_correlations.csv
│   ├── genre_audio_summary.csv
│   ├── spotify_correlation_drivers.png
│   ├── spotify_genre_audio_profile.png
│   ├── spotify_popularity_trends.png
│   ├── summary.json
│   └── yearly_audio_trends.csv
├── src/
│   ├── __init__.py
│   ├── generate_data.py
│   └── analyze.py
├── tests/test_eda.py
├── requirements.txt
└── README.md
```

## Quickstart

```bash
pip install -r requirements.txt
python -m src.generate_data
python -m src.analyze
python -m pytest -v
```
