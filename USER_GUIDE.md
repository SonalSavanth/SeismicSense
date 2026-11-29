# SeismicSense — Hosted Website User Guide

This guide explains every page, button, chart, and control in the hosted **SeismicSense** web app (`http://localhost:5173`): **what** each element does, **how** to use it, and **why** it is there.

---

## Global Header & Navigation (Always Visible)

### 1. Backend Status Pill (`FastAPI Connected` / `Backend Offline`)
- **What it does:** Shows whether the React frontend (`localhost:5173`) can reach the Python FastAPI backend (`localhost:8000`).
- **How to use it:** Glance at the dot—green means data and live ML predictions are ready; red means you need to start `uvicorn backend.api:app --reload --port 8000`.
- **Why:** Separates frontend rendering from backend ML processing and confirms both servers are running properly.

### 2. `Re-Run ML Pipeline` Button
- **What it does:** Triggers `POST /api/pipeline/run`, which runs `orchestrator.py` (all 5 Python agents) on the backend and displays the live terminal output in a **Backend Pipeline Execution Log** box.
- **How to use it:** Click it once and wait ~5–25 seconds. When it finishes, the dashboard automatically refreshes with the newly trained model and outputs.
- **Why:** Proves during a live demo that the ML training, evaluation, and map generation actually run end-to-end on demand rather than being static screenshots.

### 3. Four Navigation Tabs
Switches between the four pages of the app without reloading:
1. **`1. Map & Timeline Explorer`** — Explore all 9,179 labeled historical Apollo events visually.
2. **`2. Unclassified Predictions`** — Explore and plot the 3,612 previously `unclassified` Apollo events labeled by our trained Random Forest.
3. **`3. Live Signal Classifier`** — Test the trained Random Forest model on custom or preset seismic signals.
4. **`4. Outputs & Exports`** — View and download the generated PNG figures and CSV deliverables.

---

## Page 1: `1. Map & Timeline Explorer`

### A. KPI Summary Strip (4 Cards at the Top)
- **What it does:** Displays headline numbers from `/api/summary`:
  - **Classified Events:** Total target events (`9,179`).
  - **Located on Map:** Events with resolved latitude/longitude (`5,144`).
  - **Deep Moonquake F1:** Model F1 score on the dominant class (`deep_MQ`).
  - **Apollo Stations:** The 4 active seismic stations (`S12`, `S14`, `S15`, `S16`).
- **How to use it:** Read-only overview; updates automatically if you re-run the pipeline.
- **Why:** Gives a quick snapshot of dataset scale, coordinate coverage, and model performance.

### B. Filter Bar (Class Pills + Mission Year Slider)
- **What it does:** Filters the Map, Timeline, and Event Log simultaneously by calling `/api/events`.
- **How to use it:**
  - Click any class pill (**`All Classes`**, **`deep_MQ`**, **`meteoroid`**, **`shallow_MQ`**, **`artificial`**) to isolate that event type.
  - Drag the **`Mission Year ≤`** slider (`1969` to `1977`) to watch lunar seismic detections accumulate year by year as more Apollo stations were deployed.
- **Why:** Helps you inspect rare classes (like the 28 `shallow_MQ` or 9 `artificial` events) without them being buried under 7,082 deep moonquakes.

### C. Selenographic Moonquake Map (Left Panel)
- **What it does:** Plots all located seismic events onto a dark equirectangular projection (`-180°` to `+180°` longitude, `-90°` to `+90°` latitude) over the NASA LRO lunar surface image, along with the 4 Apollo stations (`S12`, `S14`, `S15`, `S16`) shown as white triangles.
- **How to use it:**
  - Circle size reflects `log_amplitude` (stronger events appear larger).
  - **Hover over or click** any colored dot to populate the **Inspector Bar** directly below the map with its predicted class, UTC timestamp, true label, confidence %, coordinates, and nest ID.
- **Why:** Shows *where* moonquakes cluster on the Moon (especially near the nearside Apollo station network) and lets you verify individual predictions.

### D. ML Model Evaluation Panel (Right Panel)
- **What it does:** Displays the held-out test-set **Macro-F1 Score**, **Test Accuracy**, a **4×4 Confusion Matrix** (`Rows = True`, `Cols = Predicted`), and the **Honest Limitation** callout.
- **How to use it:** Compare diagonal cells (correct predictions, highlighted in cyan) against off-diagonal cells (mistakes).
- **Why:** Demonstrates honest ML evaluation—showing that while overall accuracy is high, Macro-F1 is lower because rare classes (`shallow_MQ`, `artificial`) cannot be separated cleanly without raw waveforms and without leaking coordinates/dates.

### E. Apollo Seismic Activity Timeline (1969–1977)
- **What it does:** Plots events across 4 horizontal swimlanes (`artificial`, `shallow_MQ`, `meteoroid`, `deep_MQ`) over the 8-year ALSEP mission window (`1969–1977`).
- **How to use it:** Hover over any dot on a swimlane to inspect that event in the Map Inspector bar above.
- **Why:** Reveals *when* events occurred—for example, artificial impacts only occurred during the 1969–1972 Apollo landings, whereas deep moonquakes continued until ALSEP shutdown in 1977.

### F. Classified Seismic Event Log (Bottom Table)
- **What it does:** Lists up to 50 matching records from the current filter (`Timestamp`, `Predicted Class`, `True Label`, `Confidence`, `Coordinates`, `Nest`, `Stations`).
- **How to use it:** Scroll through rows or **click any row** to highlight that event in the Map Inspector.
- **Why:** Provides row-level transparency so you can compare the model's prediction against the NASA PDS ground-truth label.

---

## Page 2: `2. Unclassified Predictions`

### What it does
Visualizes the **3,612 historical Apollo events** that were marked `unclassified` in the original NASA PDS catalog and have now been labeled by our trained Random Forest (`3,465` `deep_MQ` and `147` `meteoroid`).

### How to use it
1. **KPI Strip:** See the count of unclassified events shown, predicted `deep_MQ` vs `meteoroid` split, and mean prediction confidence.
2. **Filter Bar:** Filter by predicted class (`All Predicted`, `deep_MQ`, `meteoroid`, etc.) or drag the **`Mission Year ≤`** slider (`1969–1977`).
3. **Map + Signal Feature Space Plot:**
   - The left panel shows the LRO lunar map (noting that NASA PDS did not resolve coordinates for `unclassified` events).
   - The right panel plots **`log(1 + Amplitude)` vs. Detecting Stations (`n_stations`)** colored by predicted class—hover over any point to inspect its UTC timestamp and confidence.
4. **Timeline & Event Log:** Inspect when those 3,612 events occurred across `1969–1977` and click any row in the bottom table to inspect it.

### Why it is there
Demonstrates the practical scientific payoff of the ML model: turning 3,612 unlabeled Apollo records into structured, inspectable predictions.

---

## Page 3: `3. Live Signal Classifier`

### What it does
Runs **real-time Machine Learning inference** (`POST /api/predict`) using the saved Random Forest model (`outputs/model.joblib`).

### How to use it
1. **Quick Presets:** Click one of the 4 preset buttons (**`Typical Deep Moonquake`**, **`Energetic Shallow Quake`**, **`Meteoroid Impact`**, **`Apollo S-IVB Booster Crash`**) to auto-fill realistic Apollo values, *or* type your own numbers into the 5 input fields:
   - **Peak Amplitude** (signal strength proxy)
   - **Stations Detecting (`0–15`)** (how many station channels registered shaking)
   - **Signal Quality Grade (`A/B/C/D`)** (arrival clarity)
   - **Day of Year (`1–366`)** (converted into the 27.3-day lunar tidal phase)
   - **UTC Hour of Day (`0–23`)** (converted into the 24-hour diurnal cycle)
2. Click **`Classify Signal`**.
3. Read the **Model Prediction** card on the right, which shows the winning class, overall confidence %, and horizontal probability bars for all 4 classes.

### Why it is there
Turns the site from a read-only data viewer into a **working ML application** where anyone can experiment with how amplitude, station count, and tidal phase affect the classifier's decision.

---

## Page 4: `4. Outputs & Exports`

### What it does
Displays and serves all generated project deliverables directly from the `outputs/` folder via `GET /api/outputs/{filename}`:
1. **`classified_events.csv`** (Deliverable 1 — full table of 9,179 labeled events)
2. **`unclassified_predictions.csv`** (3,612 newly classified `unclassified` events)
3. **`lunar_map.png`** (Deliverable 2a — high-res dark topographic contour map)
4. **`timeline.png`** (Deliverable 2b — 1969–1977 seismic swimlane timeline)
5. **`confusion_matrix.png`** (Test-set evaluation heatmap)

### How to use it
- Scroll through the rendered high-resolution PNG charts directly in the browser.
- Click **`Download CSV`** or **`Download PNG`** on any card to save the file locally.

### Why it is there
Ensures every artifact required for your college submission is directly accessible, inspectable, and downloadable from the hosted website itself.
