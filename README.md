# SeismicSense: Apollo Moonquake Map 2.0
> **NASA Space Apps Challenge**: Make a Moonquake Map 2.0  
> Cooperating Python ML agents, a FastAPI REST backend, and a React + Vite interactive Mission Control dashboard for classifying and mapping Apollo lunar seismic records (1969–1977).

---

## 1. Project Overview & Deliverables
This repository contains a full-stack ML & visualization solution for the Apollo Passive Seismic Experiment (PSE) catalog from NASA's Planetary Data System (PDS).

### Generated Deliverables (`outputs/`):
1. **Labeled Classification Results**: [`outputs/classified_events.csv`](outputs/classified_events.csv) — 9,179 labeled Apollo events with predicted classes, confidence scores, and train/test split flags.
2. **Unclassified Event Predictions**: [`outputs/unclassified_predictions.csv`](outputs/unclassified_predictions.csv) — 3,612 previously `unclassified` Apollo events labeled by our trained Random Forest (`3,465` `deep_MQ`, `147` `meteoroid`).
3. **Trained Model**: [`outputs/model.joblib`](outputs/model.joblib) — Saved 200-tree balanced Random Forest model powering live inference.
4. **Global Moonquake Topo Map**: [`outputs/lunar_map.png`](outputs/lunar_map.png) — Dark-themed selenographic map with Apollo stations (`S12`, `S14`, `S15`, `S16`), topographic contours, and colored event markers.
5. **Seismic Timeline**: [`outputs/timeline.png`](outputs/timeline.png) — Chronological swimlane visualization across 1969–1977.
6. **Confusion Matrix**: [`outputs/confusion_matrix.png`](outputs/confusion_matrix.png) — Multi-class evaluation on the held-out nest-grouped test split.

---

## 2. Architecture (Agents + FastAPI Backend + React Frontend)

```
SeismicSense/
├── agents/                    # 5 plain Python pipeline modules
│   ├── loader.py              # Agent 1: Downloads NASA PDS catalogs & merges station locations
│   ├── preprocessor.py        # Agent 2: Builds 7 leak-free features & nest-grouped splits
│   ├── classifier.py          # Agent 3: Trains Random Forest, evaluates, predicts unclassified events
│   ├── mapper.py              # Agent 4: Generates static lunar_map.png
│   └── reporter.py            # Agent 5: Generates timeline.png & README.md
├── backend/
│   └── api.py                 # FastAPI REST API (port 8000): /api/summary, /api/events, /api/unclassified, /api/predict
├── frontend/                  # React + Vite dashboard (port 5173)
│   └── src/components/        # LunarMap, Timeline, UnclassifiedExplorer, LiveClassifier, OutputsGallery, MetricsPanel
├── data/                      # Cached NASA PDS CSVs, features, and LRO basemap
├── outputs/                   # Generated CSVs, model.joblib, and PNGs
├── orchestrator.py            # Single-command runner for all 5 pipeline phases
├── PROJECT_EXPLANATION.md     # Comprehensive teacher/viva Q&A guide
├── USER_GUIDE.md              # Page-by-page guide to using the React web app
└── requirements.txt
```

---

## 3. Machine Learning Methodology & Anti-Leakage Design
- **Zero Coordinate/Date Leakage**: Latitude, longitude, depth, nest ID, and raw `day_of_year` are strictly excluded from training features so the model cannot memorize locations or the 9 specific crash dates of artificial impacts.
- **7 Signal & Cycle Features**: `log_amplitude`, `n_stations`, `quality_score`, `tidal_sin`, `tidal_cos` (27.3-day lunar tidal cycle), `hour_sin`, and `hour_cos` (24-hour diurnal cycle).
- **Nest-Grouped Stratified Split**: `StratifiedGroupKFold(n_splits=5)` keeps all events from the same deep moonquake nest (`A1`, `A2`, etc.) strictly in train (`7,549`) or test (`1,630`).

### Test-Set Evaluation (1,630 Held-Out Events):
- **Accuracy**: 78.0%
- **Macro-F1 Score**: 0.3115
- **Deep Moonquakes (`deep_MQ`)**: F1 = 0.87 (Precision: 0.79, Recall: 0.97)
- **Meteoroid Impacts (`meteoroid`)**: F1 = 0.37 (Precision: 0.70, Recall: 0.25)

---

## 4. How to Run

### Option A: Run the ML Pipeline Only
```bat
cd "SeismicSense"
.\venv\Scripts\python.exe orchestrator.py
```

### Option B: Run the Full Web App (Backend + React Frontend)
**Terminal 1 — FastAPI Backend (port 8000):**
```bat
cd "SeismicSense"
.\venv\Scripts\python.exe -m uvicorn backend.api:app --reload --port 8000
```

**Terminal 2 — React Frontend (port 5173):**
```bat
cd "SeismicSense\frontend"
npm.cmd run dev
```
Open **`http://localhost:5173`** in your browser.
