"""
api.py — FastAPI Backend Server for SeismicSense
------------------------------------------------
Exposes the ML pipeline outputs, live model inference, downloadable artifacts,
and pipeline runner as a clean REST API for the React frontend.
"""

import os
import subprocess
import sys
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUTPUT_DIR = os.path.join(ROOT_DIR, "outputs")
RESULTS_CSV = os.path.join(OUTPUT_DIR, "classified_events.csv")
UNCLASSIFIED_RESULTS_CSV = os.path.join(OUTPUT_DIR, "unclassified_predictions.csv")
MODEL_JOBLIB = os.path.join(OUTPUT_DIR, "model.joblib")
BASEMAP_JPG = os.path.join(ROOT_DIR, "data", "lola", "lroc_color_poles_1k.jpg")
ORCHESTRATOR_PY = os.path.join(ROOT_DIR, "orchestrator.py")

TARGET_CLASSES = ["deep_MQ", "shallow_MQ", "meteoroid", "artificial"]
ALLOWED_OUTPUTS = {
    "lunar_map.png": "image/png",
    "timeline.png": "image/png",
    "confusion_matrix.png": "image/png",
    "classified_events.csv": "text/csv",
    "unclassified_predictions.csv": "text/csv",
}

APOLLO_STATIONS = [
    {"id": "S12", "name": "Apollo 12 (Oceanus Procellarum)", "lat": -3.010, "lon": -23.425},
    {"id": "S14", "name": "Apollo 14 (Fra Mauro)", "lat": -3.644, "lon": -17.478},
    {"id": "S15", "name": "Apollo 15 (Hadley-Apennine)", "lat": 26.134, "lon": 3.630},
    {"id": "S16", "name": "Apollo 16 (Descartes Highlands)", "lat": -8.976, "lon": 15.499},
]

app = FastAPI(title="SeismicSense API", version="2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class SignalInput(BaseModel):
    amplitude: float = 3.0
    n_stations: int = 4
    quality: str = "A"
    day_of_year: int = 105
    hour: int = 12


def _load_results() -> pd.DataFrame:
    df = pd.read_csv(RESULTS_CSV)
    df["year"] = pd.to_datetime(df["time_abs"], errors="coerce").dt.year
    return df


@app.get("/api/health")
def health():
    return {"status": "ok", "has_results": os.path.exists(RESULTS_CSV), "has_model": os.path.exists(MODEL_JOBLIB)}


@app.get("/api/summary")
def get_summary():
    df = _load_results()
    test_df = df[df["is_test_set"] == True]
    y_true, y_pred = test_df["event_type"], test_df["predicted_type"]

    unclass_summary = {}
    if os.path.exists(UNCLASSIFIED_RESULTS_CSV):
        udf = pd.read_csv(UNCLASSIFIED_RESULTS_CSV)
        unclass_summary = {
            "total": int(len(udf)),
            "counts": udf["predicted_type"].value_counts().to_dict(),
        }

    return {
        "total_events": int(len(df)),
        "located_events": int((df["lat"].notna() & df["lon"].notna()).sum()),
        "test_samples": int(len(test_df)),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "classes": TARGET_CLASSES,
        "class_counts": df["predicted_type"].value_counts().to_dict(),
        "true_counts": df["event_type"].value_counts().to_dict(),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=TARGET_CLASSES).tolist(),
        "stations": APOLLO_STATIONS,
        "unclassified_summary": unclass_summary,
    }


@app.get("/api/events")
def get_events(
    event_type: str = Query("all"),
    located_only: bool = Query(False),
    year_min: int = Query(1969),
    year_max: int = Query(1977),
    limit: int = Query(3000, ge=1, le=10000),
):
    df = _load_results()
    if event_type != "all":
        df = df[df["predicted_type"] == event_type]
    if located_only:
        df = df[df["lat"].notna() & df["lon"].notna()]
    df = df[(df["year"] >= year_min) & (df["year"] <= year_max)]
    df = df.sort_values(by=["confidence"], ascending=False).head(limit)

    cols = [
        "time_abs", "year", "event_type", "predicted_type",
        "confidence", "lat", "lon", "depth_km", "nest",
        "log_amplitude", "n_stations", "is_test_set",
    ]
    clean = df[cols].replace({np.nan: None})
    return {"count": int(len(clean)), "events": clean.to_dict(orient="records")}


@app.get("/api/unclassified")
def get_unclassified(
    event_type: str = Query("all"),
    year_min: int = Query(1969),
    year_max: int = Query(1977),
    limit: int = Query(4000, ge=1, le=10000),
):
    """Return newly classified 'unclassified' Apollo events for the dedicated tab."""
    if not os.path.exists(UNCLASSIFIED_RESULTS_CSV):
        return {"count": 0, "events": []}

    df = pd.read_csv(UNCLASSIFIED_RESULTS_CSV)
    df["year"] = pd.to_datetime(df["time_abs"], errors="coerce").dt.year

    if event_type != "all":
        df = df[df["predicted_type"] == event_type]
    df = df[(df["year"] >= year_min) & (df["year"] <= year_max)]
    df = df.sort_values(by=["confidence"], ascending=False).head(limit)

    cols = [
        "time_abs", "year", "event_type", "predicted_type",
        "confidence", "lat", "lon", "depth_km", "nest",
        "log_amplitude", "n_stations",
    ]
    clean = df[cols].replace({np.nan: None})
    return {"count": int(len(clean)), "events": clean.to_dict(orient="records")}


@app.post("/api/predict")
def predict_signal(sig: SignalInput):
    """Run live Random Forest inference on user-supplied seismic signal parameters."""
    if not os.path.exists(MODEL_JOBLIB):
        raise HTTPException(status_code=404, detail="Trained model not found. Run ML pipeline first.")

    clf = joblib.load(MODEL_JOBLIB)
    quality_map = {"A": 3, "B": 2, "C": 1, "D": 0}
    tidal_phase = 2 * np.pi * (sig.day_of_year % 27.3) / 27.3
    hour_phase = 2 * np.pi * sig.hour / 24.0

    # Must match the exact 7-column order used during training in preprocessor.py
    features = pd.DataFrame([{
        "log_amplitude": float(np.log1p(max(0.0, sig.amplitude))),
        "n_stations": float(sig.n_stations),
        "quality_score": quality_map.get(sig.quality.upper(), 1),
        "tidal_sin": float(np.sin(tidal_phase)),
        "tidal_cos": float(np.cos(tidal_phase)),
        "hour_sin": float(np.sin(hour_phase)),
        "hour_cos": float(np.cos(hour_phase)),
    }])

    probs = clf.predict_proba(features)[0]
    class_probs = {cls: round(float(p), 4) for cls, p in zip(clf.classes_, probs)}
    predicted = str(clf.classes_[int(np.argmax(probs))])

    return {
        "predicted_type": predicted,
        "confidence": round(float(np.max(probs)), 4),
        "probabilities": class_probs,
    }


@app.get("/api/assets/basemap")
def get_basemap():
    return FileResponse(BASEMAP_JPG, media_type="image/jpeg")


@app.get("/api/outputs/{filename}")
def get_output_file(filename: str, download: bool = Query(False)):
    """Serve any generated deliverable from outputs/ for viewing or downloading."""
    if filename not in ALLOWED_OUTPUTS:
        raise HTTPException(status_code=404, detail="File not found")
    path = os.path.join(OUTPUT_DIR, filename)
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="File not generated yet")
    headers = {"Content-Disposition": f'attachment; filename="{filename}"'} if download else None
    return FileResponse(path, media_type=ALLOWED_OUTPUTS[filename], headers=headers)


@app.post("/api/pipeline/run")
def run_pipeline(phase: int | None = Query(None)):
    cmd = [sys.executable, ORCHESTRATOR_PY]
    if phase is not None:
        cmd.extend(["--phase", str(phase)])
    result = subprocess.run(cmd, cwd=ROOT_DIR, capture_output=True, text=True, timeout=120)
    return {
        "success": result.returncode == 0,
        "returncode": result.returncode,
        "output": result.stdout + ("\n" + result.stderr if result.stderr else ""),
    }
