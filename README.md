# Spotify KNN Genre Classifier

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/FikayoOlorode/spotify-knn-classifier/blob/main/spotify_knn_follow_along.ipynb)

1. Click the badge above to open this project live in Google Colab
2. In Colab, click File > Save a copy in Drive. Your work then saves to your own Drive.
3. Run the cells from top to bottom with Shift + Enter.

----

An end-to-end machine learning project and interactive **Flask** web application demonstrating **K-Nearest Neighbors (KNN)** classification on real Spotify audio features. Built as an undergraduate machine learning group project to show how distance metrics, feature scaling, and neighborhood size ($K$) affect classification performance.

## Overview

The model uses eight numeric audio features of a song: `danceability`, `energy`, `loudness`, `speechiness`, `acousticness`, `instrumentalness`, `valence` and `tempo`. It classifies each track into one of four genres:
- **Classical**
- **Hip-Hop**
- **Acoustic**
- **Metal**

## Key Findings & Benchmark Results

We use a balanced sample of **1,000 unique tracks**, 250 per genre. Duplicates are removed by `track_id` before the split, to prevent data leakage. The train-test split is 80/20 and stratified:

| Experiment Configuration | Accuracy | Key Takeaway |
| :--- | :---: | :--- |
| **Unscaled KNN ($K=5$, Euclidean)** | `55.5%` | Raw `tempo` (48–214 BPM) and `loudness` (-41 to -1.4 dB) dominate distance calculations and drown out `0–1` features. |
| **StandardScaled KNN ($K=5$, Euclidean)** | `75.0%` | Standardizing features ($\mu = 0, \sigma = 1$) yields a **+19.5 percentage point** accuracy jump. |
| **5-Fold Cross-Validation ($K=7$, Euclidean)** | `81.6%` | Optimal odd $K$ balances overfitting ($K=1$) and boundary over-smoothing ($K=25$). |
| **Final Held-Out Test Set ($K=7$, Euclidean)** | `76.0%` | Strong separation on **Classical** (`0.85` F1) and **Metal** (`0.83` F1). **Acoustic** (`0.59` F1) overlaps between Classical instrumentation and mid-tempo Hip-Hop. |

## Interactive Web App Features (`app.py`)

- **5-Step Presentation Guide Bar:** Built-in walkthrough stepping through neighborhood voting, genre overlap, $K=1$ overfitting, Euclidean vs. Manhattan distance, and live `StandardScaler` toggling.
- **Real-Time Audio Feature Sliders & Presets:** Adjust all 8 audio features or load genre presets to see predictions update instantaneously.
- **2D Audio Space Projection:** Live scatter plot (`Energy` vs. `Acousticness`) drawing dashed vectors from the mystery track to its $K$ nearest training songs.
- **Live Voting Breakdown:** Displays exact vote counts and a ranked table of the $K$ closest real Spotify tracks and their feature-space distances.

## Project Structure

```text
spotify-knn-classifier/
├── app.py               # Self-contained Flask backend and light-theme UI
├── dataset.csv          # Filtered/full Kaggle Spotify Tracks Dataset
├── requirements.txt     # Python package dependencies
└── README.md            # Project documentation
```

## Quick Start (Run Locally)

1. **Clone the repository:**
   ```bash
   git clone https://github.com/FikayoOlorode/spotify-knn-classifier.git
   cd spotify-knn-classifier
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Ensure `dataset.csv` is present:**
   If `dataset.csv` is not already in the folder, download the **Spotify Tracks Dataset** (by Maharshi Pandya) from Kaggle and place `dataset.csv` in the root directory.

4. **Start the local server:**
   ```bash
   python app.py
   ```
   Open **`http://127.0.0.1:5000`** in your browser.

*(Optional)* To share the live demo with an audience across different networks during a presentation, expose port `5000` temporarily using Cloudflare Tunnel:
```bash
cloudflared tunnel --url http://127.0.0.1:5000
```

## Dataset Attribution

Audio features and metadata are sourced from the [Spotify Tracks Dataset on Kaggle](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset).
