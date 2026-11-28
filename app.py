import os
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template_string, request
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

app = Flask(__name__)

GENRES = ["classical", "hip-hop", "acoustic", "metal"]
FEATURES = [
    "danceability", "energy", "loudness", "speechiness",
    "acousticness", "instrumentalness", "valence", "tempo"
]

# ==========================================
# LOAD & PREPARE DATA (MATCHES COLAB PIPELINE)
# ==========================================
if not os.path.exists("dataset.csv"):
    raise FileNotFoundError(
        "dataset.csv not found! Place Kaggle's dataset.csv in the same folder as app.py."
    )

df = pd.read_csv("dataset.csv")
df = df[df["track_genre"].isin(GENRES)].drop_duplicates(subset=["track_id"])
df = df.dropna(subset=FEATURES + ["track_name", "artists"])

df_sample = pd.concat(
    [g.sample(n=250, random_state=42) for _, g in df.groupby("track_genre")],
    ignore_index=True
)

X = df_sample[FEATURES]
y = df_sample["track_genre"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

train_metadata = df_sample.loc[
    X_train.index, ["track_name", "artists", "track_genre", "energy", "acousticness"]
].reset_index(drop=True)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Compute exact slide benchmark metrics on startup
acc_unscaled_5 = accuracy_score(
    y_test, KNeighborsClassifier(n_neighbors=5).fit(X_train, y_train).predict(X_test)
)
acc_scaled_5 = accuracy_score(
    y_test, KNeighborsClassifier(n_neighbors=5).fit(X_train_scaled, y_train).predict(X_test_scaled)
)
acc_best_7 = accuracy_score(
    y_test, KNeighborsClassifier(n_neighbors=7).fit(X_train_scaled, y_train).predict(X_test_scaled)
)

# Background points for the live 2D Energy vs. Acousticness projection map
scatter_points = train_metadata[["energy", "acousticness", "track_genre", "track_name"]].to_dict(
    orient="records"
)


@app.route("/")
def index():
    return render_template_string(
        HTML_TEMPLATE,
        acc_unscaled=f"{acc_unscaled_5 * 100:.1f}%",
        acc_scaled=f"{acc_scaled_5 * 100:.1f}%",
        acc_best=f"{acc_best_7 * 100:.1f}%",
        scatter_points=scatter_points,
    )


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    k = int(data.get("k", 7))
    metric = data.get("metric", "euclidean")
    use_scaling = bool(data.get("use_scaling", True))

    input_values = [[float(data[f]) for f in FEATURES]]
    query_df = pd.DataFrame(input_values, columns=FEATURES)

    if use_scaling:
        X_tr = X_train_scaled
        X_te = X_test_scaled
        query_vec = scaler.transform(query_df)
    else:
        X_tr = X_train.values
        X_te = X_test.values
        query_vec = query_df.values

    model = KNeighborsClassifier(n_neighbors=k, metric=metric)
    model.fit(X_tr, y_train)

    current_test_acc = accuracy_score(y_test, model.predict(X_te))
    pred_genre = model.predict(query_vec)[0]
    distances, indices = model.kneighbors(query_vec)

    neighbors = []
    vote_counts = {g: 0 for g in GENRES}

    for rank, (dist, idx) in enumerate(zip(distances[0], indices[0]), start=1):
        row = train_metadata.iloc[idx]
        genre = row["track_genre"]
        vote_counts[genre] += 1
        neighbors.append({
            "rank": rank,
            "track_name": row["track_name"],
            "artists": row["artists"],
            "genre": genre,
            "distance": round(float(dist), 3),
            "energy": float(row["energy"]),
            "acousticness": float(row["acousticness"]),
        })

    return jsonify({
        "predicted_genre": pred_genre,
        "test_accuracy": f"{current_test_acc * 100:.1f}%",
        "vote_counts": vote_counts,
        "neighbors": neighbors,
        "query_energy": float(data["energy"]),
        "query_acousticness": float(data["acousticness"]),
    })


HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Spotify KNN Genre Classifier — Live Presentation Demo</title>
  <style>
    :root {
      --bg: #f1f5f9;
      --card: #ffffff;
      --card-hover: #f8fafc;
      --border: #cbd5e1;
      --text: #0f172a;
      --muted: #475569;
      --green: #16a34a;
      --green-soft: #dcfce7;
      --green-border: #86efac;
      --metal: #dc2626;
      --classical: #2563eb;
      --hiphop: #d97706;
      --acoustic: #059669;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      background: var(--bg);
      color: var(--text);
      padding: 18px;
      line-height: 1.4;
    }
    .container { max-width: 1340px; margin: 0 auto; }

    /* Header */
    header {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 14px;
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 14px 20px;
      margin-bottom: 14px;
      box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
    }
    .title-group h1 { font-size: 1.5rem; font-weight: 800; letter-spacing: -0.02em; color: var(--text); }
    .title-group h1 span { color: var(--green); }
    .title-group p { color: var(--muted); font-size: 0.88rem; margin-top: 2px; }
    .stats-bar { display: flex; gap: 10px; flex-wrap: wrap; }
    .stat-pill {
      background: #f8fafc;
      border: 1px solid var(--border);
      padding: 7px 13px;
      border-radius: 10px;
      font-size: 0.8rem;
      color: var(--muted);
    }
    .stat-pill strong { display: block; font-size: 1.05rem; color: var(--green); }
    .stat-pill.warn { background: #fef2f2; border-color: #fecaca; }
    .stat-pill.warn strong { color: #dc2626; }

    /* Live Audience Guide Bar */
    .guide-banner {
      background: #ffffff;
      border: 2px solid #93c5fd;
      border-left: 6px solid #2563eb;
      border-radius: 12px;
      padding: 12px 16px;
      margin-bottom: 16px;
      box-shadow: 0 2px 6px rgba(37, 99, 235, 0.08);
    }
    .guide-top {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
      margin-bottom: 8px;
    }
    .guide-steps { display: flex; flex-wrap: wrap; gap: 6px; }
    .step-pill {
      background: #eff6ff;
      color: #1e40af;
      border: 1px solid #bfdbfe;
      padding: 5px 11px;
      border-radius: 99px;
      font-size: 0.78rem;
      font-weight: 700;
      cursor: pointer;
      transition: 0.15s;
    }
    .step-pill:hover { background: #dbeafe; }
    .step-pill.active { background: #2563eb; color: #ffffff; border-color: #2563eb; }
    .guide-nav { display: flex; gap: 6px; }
    .nav-btn {
      background: #f8fafc;
      border: 1px solid var(--border);
      color: var(--text);
      padding: 5px 12px;
      border-radius: 8px;
      font-size: 0.8rem;
      font-weight: 700;
      cursor: pointer;
    }
    .nav-btn:hover { background: #e2e8f0; }
    .guide-text {
      font-size: 0.94rem;
      color: #0f172a;
      display: flex;
      flex-wrap: wrap;
      gap: 14px;
      align-items: baseline;
    }
    .guide-badge {
      background: #dbeafe;
      color: #1e3a8a;
      font-weight: 800;
      font-size: 0.75rem;
      padding: 2px 8px;
      border-radius: 6px;
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }

    /* Main Grid */
    .grid {
      display: grid;
      grid-template-columns: 430px 1fr;
      gap: 18px;
    }
    @media (max-width: 980px) { .grid { grid-template-columns: 1fr; } }

    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 18px;
      box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
    }
    .section-title {
      font-size: 0.8rem;
      text-transform: uppercase;
      letter-spacing: 0.07em;
      color: var(--muted);
      margin-bottom: 11px;
      font-weight: 800;
    }

    /* Presets */
    .presets { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-bottom: 16px; }
    .preset-btn {
      background: #f8fafc;
      color: var(--text);
      border: 1px solid var(--border);
      padding: 9px 11px;
      border-radius: 8px;
      font-size: 0.84rem;
      font-weight: 700;
      cursor: pointer;
      transition: 0.15s;
      text-align: left;
    }
    .preset-btn:hover { border-color: var(--green); background: var(--green-soft); color: #14532d; }

    /* Hyperparameter Bar */
    .controls-row {
      display: grid;
      grid-template-columns: 1fr 1fr 1fr;
      gap: 9px;
      background: #f8fafc;
      padding: 11px;
      border-radius: 10px;
      border: 1px solid var(--border);
      margin-bottom: 16px;
    }
    .control-box label {
      display: block;
      font-size: 0.7rem;
      color: var(--muted);
      margin-bottom: 4px;
      text-transform: uppercase;
      font-weight: 800;
    }
    select, .toggle-btn {
      width: 100%;
      background: #ffffff;
      color: var(--text);
      border: 1px solid #94a3b8;
      padding: 7px 8px;
      border-radius: 6px;
      font-size: 0.83rem;
      font-weight: 700;
      cursor: pointer;
    }
    .toggle-btn.on { background: #dcfce7; border-color: #16a34a; color: #15803d; }
    .toggle-btn.off { background: #fee2e2; border-color: #dc2626; color: #b91c1c; }

    /* Sliders */
    .slider-item { margin-bottom: 11px; }
    .slider-header {
      display: flex;
      justify-content: space-between;
      font-size: 0.84rem;
      margin-bottom: 2px;
    }
    .slider-header span.hint { color: var(--muted); font-size: 0.75rem; }
    .slider-val { font-family: monospace; color: #15803d; font-weight: 800; font-size: 0.9rem; }
    input[type="range"] {
      width: 100%;
      accent-color: var(--green);
      cursor: pointer;
    }

    /* Right Panel */
    .top-results {
      display: grid;
      grid-template-columns: 1.05fr 1fr;
      gap: 16px;
      margin-bottom: 16px;
    }
    @media (max-width: 720px) { .top-results { grid-template-columns: 1fr; } }

    .prediction-banner {
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      background: linear-gradient(145deg, #f0fdf4, #ffffff);
      border: 1.5px solid var(--green-border);
    }
    .pred-label { font-size: 0.78rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.08em; font-weight: 800; }
    .pred-genre {
      font-size: 2.55rem;
      font-weight: 900;
      letter-spacing: -0.02em;
      margin: 4px 0;
      text-transform: uppercase;
    }
    .live-acc { font-size: 0.85rem; color: var(--muted); margin-bottom: 12px; }
    .live-acc strong { color: var(--text); font-size: 0.95rem; }

    .vote-bars { display: flex; flex-direction: column; gap: 7px; }
    .vote-row { display: grid; grid-template-columns: 78px 1fr 40px; align-items: center; gap: 8px; font-size: 0.83rem; }
    .bar-bg { background: #e2e8f0; height: 10px; border-radius: 99px; overflow: hidden; }
    .bar-fill { height: 100%; border-radius: 99px; transition: width 0.25s ease; }

    /* 2D Map */
    .map-card { display: flex; flex-direction: column; align-items: center; justify-content: center; }
    canvas {
      background: #f8fafc;
      border: 1px solid var(--border);
      border-radius: 10px;
      width: 100%;
      max-width: 390px;
      height: 235px;
    }
    .legend { display: flex; gap: 11px; font-size: 0.76rem; color: var(--muted); margin-top: 8px; flex-wrap: wrap; font-weight: 600; }
    .legend span { display: inline-flex; align-items: center; gap: 5px; }
    .dot { width: 9px; height: 9px; border-radius: 50%; display: inline-block; }

    /* Neighbors Table */
    table { width: 100%; border-collapse: collapse; font-size: 0.88rem; }
    th {
      text-align: left;
      color: var(--muted);
      font-size: 0.74rem;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      padding: 8px 10px;
      border-bottom: 2px solid var(--border);
      background: #f8fafc;
    }
    td { padding: 9px 10px; border-bottom: 1px solid #e2e8f0; }
    tr:hover td { background: var(--card-hover); }
    .badge {
      padding: 3px 9px;
      border-radius: 99px;
      font-size: 0.74rem;
      font-weight: 800;
      text-transform: uppercase;
    }
    .badge-metal { background: #fee2e2; color: #b91c1c; }
    .badge-classical { background: #dbeafe; color: #1d4ed8; }
    .badge-hip-hop { background: #fef3c7; color: #b45309; }
    .badge-acoustic { background: #d1fae5; color: #047857; }
    .dist-cell { font-family: monospace; color: var(--muted); font-weight: 700; }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div class="title-group">
        <h1>Spotify <span>KNN</span> Genre Classifier</h1>
        <p>Interactive Nearest-Neighbor Explorer • 800 Training Tracks • 4 Genres</p>
      </div>
      <div class="stats-bar">
        <div class="stat-pill warn"><span>Unscaled (K=5)</span><strong>{{ acc_unscaled }}</strong></div>
        <div class="stat-pill"><span>StandardScaled (K=5)</span><strong>{{ acc_scaled }}</strong></div>
        <div class="stat-pill"><span>Optimal Tuned (K=7)</span><strong>{{ acc_best }}</strong></div>
      </div>
    </header>

    <!-- BUILT-IN PRESENTER & AUDIENCE GUIDE BAR -->
    <div class="guide-banner">
      <div class="guide-top">
        <div class="guide-steps" id="guideSteps"></div>
        <div class="guide-nav">
          <button class="nav-btn" onclick="changeStep(-1)">← Prev</button>
          <button class="nav-btn" onclick="changeStep(1)">Next Step →</button>
        </div>
      </div>
      <div class="guide-text" id="guideContent"></div>
    </div>

    <div class="grid">
      <!-- LEFT PANEL: CONTROLS & SLIDERS -->
      <div class="card">
        <div class="section-title">1. Quick Audience Vibe Presets</div>
        <div class="presets">
          <button class="preset-btn" onclick="applyPreset('metal')">Heavy Gym Metal</button>
          <button class="preset-btn" onclick="applyPreset('acoustic')">Coffee-Shop Acoustic</button>
          <button class="preset-btn" onclick="applyPreset('hiphop')">Club Hip-Hop Beat</button>
          <button class="preset-btn" onclick="applyPreset('classical')">Orchestral Classical</button>
        </div>

        <div class="section-title">2. Live Model Hyperparameters</div>
        <div class="controls-row">
          <div class="control-box">
            <label for="kSelect">Neighbors (K)</label>
            <select id="kSelect" onchange="runPrediction()">
              <option value="1">K = 1 (Overfit)</option>
              <option value="3">K = 3</option>
              <option value="5">K = 5</option>
              <option value="7" selected>K = 7 (Optimal)</option>
              <option value="15">K = 15</option>
              <option value="25">K = 25 (Smooth)</option>
            </select>
          </div>
          <div class="control-box">
            <label for="metricSelect">Distance Metric</label>
            <select id="metricSelect" onchange="runPrediction()">
              <option value="euclidean" selected>Euclidean (L2)</option>
              <option value="manhattan">Manhattan (L1)</option>
            </select>
          </div>
          <div class="control-box">
            <label>StandardScaler</label>
            <button id="scaleBtn" class="toggle-btn on" onclick="toggleScaling()">ON (Scaled)</button>
          </div>
        </div>

        <div class="section-title">3. Tune Mystery Track Audio Features</div>
        <div id="slidersContainer"></div>
      </div>

      <!-- RIGHT PANEL: PREDICTION, 2D PROJECTION, AND VOTING NEIGHBORS -->
      <div>
        <div class="top-results">
          <div class="card prediction-banner">
            <div>
              <div class="pred-label">Predicted Genre</div>
              <div id="predGenre" class="pred-genre">METAL</div>
              <div class="live-acc">Active Model Test Accuracy: <strong id="liveTestAcc">{{ acc_best }}</strong></div>
            </div>
            <div class="vote-bars" id="voteBars"></div>
          </div>

          <div class="card map-card">
            <div class="section-title" style="align-self:flex-start;">2D Slice: Energy vs. Acousticness</div>
            <canvas id="scatterCanvas" width="390" height="235"></canvas>
            <div class="legend">
              <span><i class="dot" style="background:#dc2626"></i>Metal</span>
              <span><i class="dot" style="background:#2563eb"></i>Classical</span>
              <span><i class="dot" style="background:#d97706"></i>Hip-Hop</span>
              <span><i class="dot" style="background:#059669"></i>Acoustic</span>
              <span><i class="dot" style="background:#0f172a; border:2px solid #16a34a"></i>Mystery Song</span>
            </div>
          </div>
        </div>

        <div class="card">
          <div class="section-title" id="tableHeader">Top 7 Nearest Neighbor Songs Voting</div>
          <table>
            <thead>
              <tr>
                <th style="width:55px;">Rank</th>
                <th>Spotify Track Name</th>
                <th>Artist(s)</th>
                <th>Genre Vote</th>
                <th style="width:95px;">Distance</th>
              </tr>
            </thead>
            <tbody id="neighborsBody"></tbody>
          </table>
        </div>
      </div>
    </div>
  </div>

  <script>
    const SCATTER_POINTS = {{ scatter_points | tojson }};
    let useScaling = true;
    let currentStepIdx = 0;

    const GUIDE_STEPS = [
      {
        pill: "1. How KNN Votes",
        badge: "Step 1 • Neighborhood Voting",
        text: "We loaded a Heavy Metal mystery track. Look at the dashed lines on the 2D map and the table below: KNN finds the 7 closest real Spotify songs and lets them vote.",
        action: () => { setControls("7", "euclidean", true); applyPreset("metal"); }
      },
      {
        pill: "2. Genre Overlap",
        badge: "Step 2 • Why Acoustic Overlaps",
        text: "Coffee-Shop Acoustic with danceability lowered to 0.30. One small change flips the vote to Classical, 4 to 3. Acoustic sits between genres, which is why it had our lowest F1 score (0.59).",
        action: () => { setControls("7", "euclidean", true); applyPreset("acoustic", { danceability: 0.30 }); }
      },
      {
        pill: "3. Overfitting (K=1)",
        badge: "Step 3 • Effect of K",
        text: "Heavy Gym Metal with energy 0.80, at K = 1. A single neighbor decides, and it says Hip-Hop. Set K back to 7 and the crowd says Metal, 6 to 1. That is overfitting.",
        action: () => { setControls("1", "euclidean", true); applyPreset("metal", { energy: 0.80 }); }
      },
      {
        pill: "4. Distance Metric",
        badge: "Step 4 • Euclidean vs. Manhattan",
        text: "Restore K = 7 and switch to Manhattan (L1) distance. Notice Active Test Accuracy nudges up to 77.5% as city-block distance handles multi-feature differences cleanly.",
        action: () => { setControls("7", "manhattan", true); applyPreset("hiphop"); }
      },
      {
        pill: "5. Scaling Proof",
        badge: "Step 5 • Turning Off StandardScaler",
        text: "Watch what happens when we turn StandardScaler OFF on an Orchestral Classical track: raw Tempo (40–210 BPM) hijacks the distance math and test accuracy drops to ~55%!",
        action: () => { setControls("7", "euclidean", false); applyPreset("classical"); }
      }
    ];

    const FEATURE_CONFIG = [
      { key: "energy", label: "Energy", hint: "0 = calm, 1 = intense", min: 0, max: 1, step: 0.01, val: 0.94 },
      { key: "acousticness", label: "Acousticness", hint: "0 = electric, 1 = acoustic", min: 0, max: 1, step: 0.01, val: 0.01 },
      { key: "danceability", label: "Danceability", hint: "0 = rigid, 1 = groovy", min: 0, max: 1, step: 0.01, val: 0.44 },
      { key: "tempo", label: "Tempo (BPM)", hint: "40 – 210 BPM", min: 40, max: 210, step: 1, val: 158 },
      { key: "loudness", label: "Loudness (dB)", hint: "-40 dB quiet to 0 dB loud", min: -40, max: 0, step: 0.5, val: -4.2 },
      { key: "instrumentalness", label: "Instrumentalness", hint: "0 = vocals, 1 = no vocals", min: 0, max: 1, step: 0.01, val: 0.14 },
      { key: "speechiness", label: "Speechiness", hint: "0 = music, >0.33 = rap/spoken", min: 0, max: 1, step: 0.01, val: 0.09 },
      { key: "valence", label: "Valence (Mood)", hint: "0 = dark/sad, 1 = happy", min: 0, max: 1, step: 0.01, val: 0.32 }
    ];

    const PRESETS = {
      metal:     { energy: 0.94, acousticness: 0.01, danceability: 0.44, tempo: 158, loudness: -4.2, instrumentalness: 0.14, speechiness: 0.09, valence: 0.32 },
      acoustic:  { energy: 0.26, acousticness: 0.88, danceability: 0.54, tempo: 96,  loudness: -14.0, instrumentalness: 0.08, speechiness: 0.04, valence: 0.42 },
      hiphop:    { energy: 0.68, acousticness: 0.14, danceability: 0.84, tempo: 98,  loudness: -6.5, instrumentalness: 0.00, speechiness: 0.28, valence: 0.65 },
      classical: { energy: 0.12, acousticness: 0.96, danceability: 0.28, tempo: 84,  loudness: -22.5, instrumentalness: 0.89, speechiness: 0.04, valence: 0.18 }
    };

    const GENRE_COLORS = {
      metal: "#dc2626",
      classical: "#2563eb",
      "hip-hop": "#d97706",
      acoustic: "#059669"
    };

    function renderGuideBar() {
      document.getElementById("guideSteps").innerHTML = GUIDE_STEPS.map((s, idx) => `
        <button class="step-pill ${idx === currentStepIdx ? 'active' : ''}" onclick="selectStep(${idx})">
          ${s.pill}
        </button>
      `).join("");
      const step = GUIDE_STEPS[currentStepIdx];
      document.getElementById("guideContent").innerHTML = `
        <span class="guide-badge">${step.badge}</span>
        <span>${step.text}</span>
      `;
    }

    function selectStep(idx) {
      currentStepIdx = idx;
      renderGuideBar();
      GUIDE_STEPS[idx].action();
    }

    function changeStep(delta) {
      const next = (currentStepIdx + delta + GUIDE_STEPS.length) % GUIDE_STEPS.length;
      selectStep(next);
    }

    function setControls(kVal, metricVal, scalingBool) {
      document.getElementById("kSelect").value = kVal;
      document.getElementById("metricSelect").value = metricVal;
      useScaling = scalingBool;
      const btn = document.getElementById("scaleBtn");
      btn.className = useScaling ? "toggle-btn on" : "toggle-btn off";
      btn.innerText = useScaling ? "ON (Scaled)" : "OFF (Unscaled)";
    }

    function buildSliders() {
      const container = document.getElementById("slidersContainer");
      container.innerHTML = FEATURE_CONFIG.map(f => `
        <div class="slider-item">
          <div class="slider-header">
            <span><strong>${f.label}</strong> <span class="hint">(${f.hint})</span></span>
            <span class="slider-val" id="val_${f.key}">${f.val}</span>
          </div>
          <input type="range" id="inp_${f.key}" min="${f.min}" max="${f.max}" step="${f.step}" value="${f.val}"
                 oninput="document.getElementById('val_${f.key}').innerText = this.value; runPrediction();" />
        </div>
      `).join("");
    }

    function applyPreset(name, overrides = {}) {
      const p = { ...PRESETS[name], ...overrides };
      for (const [k, v] of Object.entries(p)) {
        document.getElementById(`inp_${k}`).value = v;
        document.getElementById(`val_${k}`).innerText = v;
      }
      runPrediction();
    }

    function toggleScaling() {
      useScaling = !useScaling;
      const btn = document.getElementById("scaleBtn");
      btn.className = useScaling ? "toggle-btn on" : "toggle-btn off";
      btn.innerText = useScaling ? "ON (Scaled)" : "OFF (Unscaled)";
      runPrediction();
    }

    function drawScatter(queryEnergy, queryAcousticness, neighbors) {
      const canvas = document.getElementById("scatterCanvas");
      const ctx = canvas.getContext("2d");
      const w = canvas.width, h = canvas.height;
      const pad = 26;

      ctx.clearRect(0, 0, w, h);

      // Subtle reference grid for light background
      ctx.strokeStyle = "#e2e8f0";
      ctx.lineWidth = 1;
      for (let i = 1; i <= 3; i++) {
        const gx = pad + (i / 4) * (w - pad * 2);
        const gy = pad + (i / 4) * (h - pad * 2);
        ctx.beginPath(); ctx.moveTo(gx, pad); ctx.lineTo(gx, h - pad); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(pad, gy); ctx.lineTo(w - pad, gy); ctx.stroke();
      }

      // Outer border
      ctx.strokeStyle = "#94a3b8";
      ctx.strokeRect(pad, pad, w - pad * 2, h - pad * 2);

      ctx.fillStyle = "#334155";
      ctx.font = "bold 11px sans-serif";
      ctx.fillText("Energy →", w - 70, h - 8);
      ctx.fillText("Acousticness ↑", 8, 16);

      const toX = e => pad + e * (w - pad * 2);
      const toY = a => (h - pad) - a * (h - pad * 2);

      // Plot all training songs
      for (const pt of SCATTER_POINTS) {
        ctx.fillStyle = GENRE_COLORS[pt.track_genre] + "80";
        ctx.beginPath();
        ctx.arc(toX(pt.energy), toY(pt.acousticness), 2.8, 0, Math.PI * 2);
        ctx.fill();
      }

      // Draw dashed lines from mystery song to its K nearest neighbors
      const qx = toX(queryEnergy), qy = toY(queryAcousticness);
      ctx.strokeStyle = "#0f172a";
      ctx.setLineDash([4, 3]);
      ctx.lineWidth = 1.6;
      for (const n of neighbors) {
        ctx.beginPath();
        ctx.moveTo(qx, qy);
        ctx.lineTo(toX(n.energy), toY(n.acousticness));
        ctx.stroke();
      }
      ctx.setLineDash([]);

      // Draw Mystery Song Marker (high contrast for light mode)
      ctx.fillStyle = "#0f172a";
      ctx.strokeStyle = "#16a34a";
      ctx.lineWidth = 3.5;
      ctx.beginPath();
      ctx.arc(qx, qy, 7, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }

    async function runPrediction() {
      const payload = {
        k: document.getElementById("kSelect").value,
        metric: document.getElementById("metricSelect").value,
        use_scaling: useScaling
      };
      for (const f of FEATURE_CONFIG) {
        payload[f.key] = document.getElementById(`inp_${f.key}`).value;
      }

      const res = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });
      const data = await res.json();

      const predEl = document.getElementById("predGenre");
      predEl.innerText = data.predicted_genre;
      predEl.style.color = GENRE_COLORS[data.predicted_genre] || "#16a34a";
      document.getElementById("liveTestAcc").innerText = data.test_accuracy;

      const kNum = parseInt(payload.k);
      const voteBars = document.getElementById("voteBars");
      voteBars.innerHTML = Object.entries(data.vote_counts)
        .sort((a, b) => b[1] - a[1])
        .map(([genre, count]) => {
          const pct = Math.round((count / kNum) * 100);
          return `
            <div class="vote-row">
              <span style="text-transform:capitalize; font-weight:700;">${genre}</span>
              <div class="bar-bg"><div class="bar-fill" style="width:${pct}%; background:${GENRE_COLORS[genre]};"></div></div>
              <span style="text-align:right; color:var(--muted); font-weight:700;">${count}/${kNum}</span>
            </div>
          `;
        }).join("");

      document.getElementById("tableHeader").innerText = `Top ${kNum} Nearest Neighbor Songs Voting`;
      document.getElementById("neighborsBody").innerHTML = data.neighbors.map(n => `
        <tr>
          <td><strong>#${n.rank}</strong></td>
          <td><strong>${n.track_name}</strong></td>
          <td style="color:var(--muted);">${n.artists}</td>
          <td><span class="badge badge-${n.genre}">${n.genre}</span></td>
          <td class="dist-cell">${n.distance.toFixed(3)}</td>
        </tr>
      `).join("");

      drawScatter(data.query_energy, data.query_acousticness, data.neighbors);
    }

    buildSliders();
    renderGuideBar();
    runPrediction();
  </script>
</body>
</html>
"""

if __name__ == "__main__":
    print("\nStarting Spotify KNN Light-Theme Demo at: http://127.0.0.1:5000\n")
    app.run(debug=False, port=5000)