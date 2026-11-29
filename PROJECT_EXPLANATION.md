# SeismicSense (Apollo Moonquake Map 2.0) — Complete Project & Viva Explanation Guide

This guide explains **every part of SeismicSense** in plain English so you can confidently present it and answer any technical or scientific question your teacher asks.

---

## 1. The 30-Second Elevator Pitch
> "My project is **SeismicSense**, inspired by the NASA Space Apps challenge *Make a Moonquake Map 2.0*. It uses real seismic data recorded by the Apollo missions between 1969 and 1977 from NASA's Planetary Data System (PDS). We built a modular 5-agent Python ML pipeline that downloads the data, engineers leakage-free features, trains a balanced Random Forest classifier to distinguish moonquakes from impacts, and serves the predictions through a **FastAPI backend** to an interactive **React dashboard** showing a lunar topographic map, a 1969–1977 timeline, and model evaluation metrics."

---

## 2. The Real-World Science & Dataset
### Where does the data come from?
- **Source:** NASA Planetary Data System (PDS) Geosciences Node (`urn:nasa:pds:apollo_seismic_event_catalog`).
- **Instruments:** Between 1969 and 1977, astronauts deployed the **ALSEP** (*Apollo Lunar Surface Experiments Package*) Passive Seismic Experiment at 4 main stations:
  - **S12 (Apollo 12):** `-3.010°` lat, `-23.425°` lon (Oceanus Procellarum)
  - **S14 (Apollo 14):** `-3.644°` lat, `-17.478°` lon (Fra Mauro)
  - **S15 (Apollo 15):** `+26.134°` lat, `+3.630°` lon (Hadley–Apennine)
  - **S16 (Apollo 16):** `-8.976°` lat, `+15.499°` lon (Descartes Highlands)
  *(Note: Apollo 11's seismometer failed after ~21 days, Apollo 13 never landed, and Apollo 17 used a different active profiling experiment.)*

### What files are downloaded?
1. `levent.1008weber.csv` — Master catalog of **13,057** seismic events (timestamps, event codes, amplitudes, quality grades, station traces).
2. `nakamura_2005_dm_locations.csv` — Coordinates and depths of Deep Moonquake *nests*.
3. `nakamura_1979_sm_locations.csv` — Coordinates and magnitudes of Shallow Moonquakes.
4. `nakamura_1983_ai_locations.csv` — Exact crash coordinates of Artificial Impacts.

### What are the event classes in the dataset?
Out of **13,057** total records:
| Class | Count | With Lat/Lon | Physical Meaning |
| :--- | ---: | ---: | :--- |
| **`deep_MQ`** | 7,082 | 5,109 | **Deep Moonquakes** (700–1,200 km deep). Triggered repeatedly by Earth's tidal pull at fixed underground clusters called *nests* (`A1`, `A2`, etc.). |
| **`meteoroid`** | 2,060 | 0 | **Meteoroid Impacts** hitting the lunar surface. |
| **`shallow_MQ`** | 28 | 27 | **Shallow Moonquakes** (~20–30 km deep). Rare, energetic tectonic quakes. |
| **`artificial`** | 9 | 8 | **Artificial Impacts** — deliberate crashes of Apollo Lunar Modules (LM) and Saturn S-IVB rocket stages used to calibrate the network. |
| *`unclassified`* | 3,612 | 0 | Ambiguous or noise events (excluded from ML training). |
| *`thermal`* | 266 | 0 | Surface cracking caused by extreme day/night heating and cooling (excluded from ML training). |

For Machine Learning, we filter to the **4 target classes**, giving **9,179 events** total (**5,144** with known coordinates for mapping).

---

## 3. System Architecture (How Everything Connects)

The project has three clean layers:

1. **Cooperating Python Agents (`agents/` + `orchestrator.py`)** — Plain Python modules, each with one job, run in sequence by `orchestrator.py`.
2. **Backend REST API (`backend/api.py`)** — A **FastAPI** server running on port `8000` that serves JSON data, model metrics, the lunar basemap image, and an endpoint to re-run the ML pipeline live.
3. **Frontend Web App (`frontend/`)** — A **React + Vite** dashboard running on port `5173` that fetches data from FastAPI and renders the interactive Moonquake Map, Timeline, Confusion Matrix, and Event Log.

---

## 4. Walkthrough of Every File (Line-by-Line Logic)

### Agent 1: `agents/loader.py` (Data Ingestion)
- **What it does:** Downloads the 4 CSVs from NASA PDS (with local caching so it doesn't re-download if already on disk).
- **Parsing:** Reads `levent.1008weber.csv`, maps historical single-letter codes (`A` → `deep_MQ`, `H` → `shallow_MQ`, `M`/`C` → `meteoroid`, `L`/`S` → `artificial`), combines `Y` (year), `JD` (Julian Day of Year), and `S` (HHMM) into a proper UTC `time_abs` timestamp, and computes `n_stations` (how many station channels detected the event) and `amplitude` (peak across `A1–A4`).
- **Location Enrichment:** Joins `lat`, `lon`, and `depth_km` from the three Nakamura tables.
- **Output:** `data/catalogs/events_raw.csv`.

### Agent 2: `agents/preprocessor.py` (Feature Engineering & Leak-Free Splitting)
- **What it does:** Filters to the 4 target classes (`9,179` rows), builds **7 clean features**, and splits the data into train (`7,549`) and test (`1,630`). It also builds the exact same 7 features for the **3,612 `unclassified` events** so the trained model can classify them later.
- **The 7 Features:**
  1. `log_amplitude`: `np.log1p(amplitude.clip(lower=0))` — cleans `-1` missing-value flags and compresses huge amplitude spikes onto a log scale.
  2. `n_stations`: Number of station trace channels that recorded the shaking.
  3. `quality_score`: Converts categorical Grade `A/B/C/D` into `3/2/1/0`.
  4. `tidal_sin`, `tidal_cos`: Sine and cosine of `(day_of_year % 27.3) / 27.3` — captures the **27.3-day lunar orbital tidal cycle** (deep moonquakes are tidally triggered).
  5. `hour_sin`, `hour_cos`: Sine and cosine of `hour / 24.0` — captures the **24-hour diurnal cycle** smoothly so hour `23` and hour `0` are treated as adjacent.
- **Train/Test Split (`StratifiedGroupKFold`):**
  - **Grouped** by `nest` ID so all events from the same deep moonquake nest (e.g. `A1`) go entirely into train OR entirely into test.
  - Events without a nest (`shallow_MQ`, `meteoroid`, `artificial`) get unique `single_event_i` IDs.
  - **Stratified** across 5 folds so rare classes still appear in both train (19 shallow, 7 artificial) and test (9 shallow, 2 artificial).
- **Outputs:** `data/events_features.csv`, `data/events_unclassified_features.csv`, and `data/splits.json`.

### Agent 3: `agents/classifier.py` (Model Training, Evaluation & Unclassified Prediction)
- **Model:** `RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42)`.
- **Why `class_weight="balanced"`?** Because `deep_MQ` (7,082) outnumbers `shallow_MQ` (28) by ~250:1. Balancing automatically increases the penalty for misclassifying rare classes during training.
- **Feature Importances Learned:**
  - `log_amplitude`: **28.3%**
  - `tidal_sin` + `tidal_cos`: **32.6%** combined (`17.6%` + `15.0%`)
  - `hour_cos` + `hour_sin`: **18.3%** combined (`9.5%` + `8.8%`)
  - `n_stations`: **13.2%**
  - `quality_score`: **7.6%**
- **Test-Set Results (1,630 held-out events):**
  - **Overall Accuracy:** `78%`
  - **Macro-F1 Score:** `0.3115`
  - `deep_MQ` (1,211): Precision `0.79`, Recall `0.97`, **F1 `0.87`**
  - `meteoroid` (408): Precision `0.70`, Recall `0.25`, **F1 `0.37`**
  - `shallow_MQ` (9): **F1 `0.00`**
  - `artificial` (2): **F1 `0.00`**
- **Classifying the `unclassified` Events:** After evaluation, `classifier.py` runs the trained Random Forest on all **3,612 previously `unclassified` events**, predicting **`3,465` `deep_MQ`** and **`147` `meteoroid`**, and saves the trained model to `outputs/model.joblib`.
- **Outputs:** `outputs/classified_events.csv`, `outputs/unclassified_predictions.csv`, `outputs/model.joblib`, and `outputs/confusion_matrix.png`.

### Agent 4 & 5: `agents/mapper.py` & `agents/reporter.py` (Static Deliverables)
- `mapper.py` generates `outputs/lunar_map.png` (dark background, NASA SVS LRO surface image + white contour lines, 5,144 located events, and Apollo stations `S12–S16` as white triangles).
- `reporter.py` generates `outputs/timeline.png` (1969–1977 swimlane chart) and `README.md`.

### Orchestrator: `orchestrator.py`
- Runs Phases 1–5 in order (`python orchestrator.py`) or any single phase (`python orchestrator.py --phase 3`).

### Backend API: `backend/api.py`
- Built with **FastAPI** and **Uvicorn**.
- Enables **CORS** so the React dev server (`localhost:5173`) can call the API (`localhost:8000`).
- Endpoints: `/api/health`, `/api/summary`, `/api/events`, `/api/unclassified`, `/api/assets/basemap`, `/api/outputs/{filename}`, `POST /api/predict`, and `POST /api/pipeline/run`.

### Frontend: `frontend/src/` (4 Tabs)
- `App.jsx`: Top-level 4-tab navigation, filters, and live pipeline runner.
- `LunarMap.jsx` + `Timeline.jsx` + `MetricsPanel.jsx`: Tab 1 (`Map & Timeline Explorer`) for the 9,179 labeled events.
- `UnclassifiedExplorer.jsx`: Tab 2 (`Unclassified Predictions`) plotting the 3,612 newly classified `unclassified` events across signal feature space (`log_amplitude` vs `n_stations`), timeline, and table.
- `LiveClassifier.jsx`: Tab 3 (`Live Signal Classifier`) running real-time inference via `POST /api/predict`.
- `OutputsGallery.jsx`: Tab 4 (`Outputs & Exports`) viewing and downloading `classified_events.csv`, `unclassified_predictions.csv`, `lunar_map.png`, `timeline.png`, and `confusion_matrix.png`.

---

## 5. Likely Teacher / Viva Questions & Model Answers

### Q1: "Why is your Macro-F1 score only 0.3115 when accuracy is 78%?"
> **Answer:** "Because the dataset has extreme class imbalance: 7,082 deep moonquakes and 2,060 meteoroids versus only 28 shallow moonquakes and 9 artificial impacts. Accuracy is dominated by the big classes, whereas **Macro-F1** averages the F1 score of all 4 classes equally. We get `0.87` F1 on deep moonquakes and `0.37` on meteoroids, but `0.00` on the 9 shallow and 2 artificial test samples. That pulls the 4-class average down to `0.3115`. Reporting Macro-F1 is the honest scientific choice so we don't hide rare-class failure behind overall accuracy."

### Q2: "Why didn't you include latitude, longitude, depth, or calendar date as input features? Wouldn't that raise accuracy?"
> **Answer:** "Yes, it would artificially raise accuracy—through **data leakage**. For example:
> 1. *Depth* is only resolved for located moonquakes (`800–1000 km` for deep, `20 km` for shallow, `0 km` for artificial), so feeding depth lets the model cheat using post-analysis labels rather than signal properties.
> 2. *Calendar date (`day_of_year`)* leaks the 9 artificial impacts because each spacecraft crash happened on one specific historical date (like Apollo 13 S-IVB on day 105 of 1970). A decision tree would just memorize those 9 dates instead of learning seismic behavior.
> Removing them makes the evaluation scientifically honest and forces the model to rely only on amplitude, station count, quality, and periodic cycles."

### Q3: "Why did you use `StratifiedGroupKFold` instead of a normal `train_test_split`?"
> **Answer:** "Deep moonquakes occur in repeating clusters called **nests** (`A1`, `A2`, etc.). Two quakes from the same nest have almost identical characteristics. If a random split puts some events from nest `A1` in training and others from `A1` in testing, the model memorizes nest `A1` instead of generalizing to unseen nests. `StratifiedGroupKFold` keeps every nest strictly on one side (train OR test) while still preserving the proportion of rare classes across folds."

### Q4: "Why did you use Random Forest instead of Deep Learning (CNN / LSTM / Transformer)?"
> **Answer:** "We are working with tabular catalog metadata (`9,179` rows, 7 numeric features) on CPU. Tree ensembles like **Random Forest** are the standard best practice for small-to-medium tabular data: they train in ~1 second, require no GPU, handle non-linear interactions like `sin/cos` phases naturally, support `class_weight='balanced'`, and give interpretable feature importances. Deep learning (like a 1D-CNN) would only make sense if we switched to raw MiniSEED time-series waveforms."

### Q5: "What does `log1p` do to amplitude, and why did you clip negative values?"
> **Answer:** "In the historical PDS catalog, `-1` is a flag for missing amplitude, and real amplitudes span from `1` to `2500`. First, `.clip(lower=0)` turns `-1` into `0` so `log` doesn't produce `divide by zero` warnings. Second, `log1p(x) = log(1 + x)` compresses extreme outliers smoothly while keeping `0` mapped to `0`."

### Q6: "Why did you encode `hour` and `tidal_phase` with `sin` and `cos`?"
> **Answer:** "Time is circular. Hour `23` and hour `0` are only 1 hour apart, not 23 hours apart. Converting an angle into `(sin, cos)` preserves that circular continuity so the model knows 23:00 is right next to 00:00, and day 27 of the lunar tidal cycle wraps smoothly back to day 0."

### Q7: "How do the React frontend and Python backend talk to each other?"
> **Answer:** "They run as two separate processes. The **FastAPI backend** runs on `http://127.0.0.1:8000` and exposes JSON endpoints like `/api/summary` and `/api/events`. The **React + Vite frontend** runs on `http://localhost:5173`. Vite's proxy forwards any `/api/*` request from React to port `8000`, so the frontend can filter events, inspect metrics, or even trigger `orchestrator.py` live via `POST /api/pipeline/run`."

### Q8: "What is the biggest limitation of this system, and how would you improve it in future work?"
> **Answer:** "Using catalog metadata alone, there isn't enough signal information to separate the 28 shallow moonquakes from meteoroid impacts without leaking coordinates or depth. The clear next step is **Phase 2 waveform integration**: downloading the raw `.mseed` (MiniSEED) seismograms using `obspy` and extracting spectral features like dominant frequency, P/S wave arrival ratios, and coda decay duration—because shallow moonquakes have distinct long-duration high-frequency codas compared to impacts."
