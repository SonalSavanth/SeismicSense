"""
reporter.py — Agent 5: Seismic Timeline & Final Reporter
--------------------------------------------------------
Generates the dark-themed Apollo Seismic Event Timeline (Deliverable 2b),
and writes a clear, concise README.md (Deliverable 3) with execution
instructions, methodology, and honest scientific limitations.

Jargon glossary:
- Swimlane chart: A timeline where distinct categories (here, event types)
  occupy their own horizontal track over time, preventing visual overlap.
- ALSEP active period: The operational lifetime of the Apollo Lunar Surface
  Experiments Package stations from July 1969 to September 1977.
"""

import os
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(__file__)
PROJECT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))
OUTPUT_DIR = os.path.join(PROJECT_DIR, "outputs")
RESULTS_CSV = os.path.join(OUTPUT_DIR, "classified_events.csv")
TIMELINE_PNG = os.path.join(OUTPUT_DIR, "timeline.png")
README_MD = os.path.join(PROJECT_DIR, "README.md")

# Consistent color palette matching the map
CLASS_COLORS = {
    "deep_MQ": "#00d2ff",     # Cyan: Deep mantle moonquakes
    "shallow_MQ": "#ff3366",  # Pink/Red: Shallow tectonic quakes
    "artificial": "#ffcc00",  # Yellow: Controlled spacecraft impacts
    "meteoroid": "#a855f7",   # Purple: Meteoroid impacts
}

# Swimlane vertical track ordering
LANE_ORDER = ["artificial", "shallow_MQ", "meteoroid", "deep_MQ"]


def generate_timeline(df: pd.DataFrame) -> str:
    """Generate a clean dark-themed swimlane timeline of all Apollo seismic events."""
    print("\n[Reporter] Generating Apollo Seismic Event Timeline (1969–1977)...")
    df = df.copy()
    df["time_abs"] = pd.to_datetime(df["time_abs"], errors="coerce")
    valid_time_df = df[df["time_abs"].notna()].copy()

    fig, ax = plt.subplots(figsize=(16, 7), facecolor="#090d16", dpi=150)
    ax.set_facecolor("#090d16")

    # Draw swimlane background bands
    lane_map = {name: i for i, name in enumerate(LANE_ORDER)}
    for i, name in enumerate(LANE_ORDER):
        ax.axhspan(i - 0.45, i + 0.45, color="#161b22", alpha=0.5, zorder=0)

    # Plot events on each swimlane
    for etype in LANE_ORDER:
        sub = valid_time_df[valid_time_df["predicted_type"] == etype]
        if sub.empty:
            continue
        lane_y = lane_map[etype]
        # Jitter slightly along the y-axis to reduce visual collision in dense regions
        jitter = np.random.normal(0, 0.08, size=len(sub))
        y_vals = np.clip(lane_y + jitter, lane_y - 0.35, lane_y + 0.35)

        sizes = np.clip(np.expm1(sub["log_amplitude"].fillna(1.0)) * 1.2, 8, 70)
        ax.scatter(
            sub["time_abs"],
            y_vals,
            c=CLASS_COLORS.get(etype, "#8b949e"),
            s=sizes,
            alpha=0.55,
            edgecolors="none",
            label=f"{etype} ({len(sub):,} events)",
            zorder=3
        )

    # Annotate key historical events
    # 1. Apollo 11 deployment (July 1969)
    ax.axvline(pd.Timestamp("1969-07-21"), color="#8b949e", linestyle=":", linewidth=0.8, alpha=0.7)
    ax.text(pd.Timestamp("1969-07-21"), 3.42, "Apollo 11 Landing", color="#8b949e", fontsize=8, ha="left", rotation=45)

    # 2. Network shutdown (Sept 30, 1977)
    ax.axvline(pd.Timestamp("1977-09-30"), color="#ff3366", linestyle=":", linewidth=0.8, alpha=0.7)
    ax.text(pd.Timestamp("1977-09-30"), 3.42, "ALSEP Decommissioned", color="#ff3366", fontsize=8, ha="right", rotation=45)

    # Configure axes
    ax.set_yticks(range(len(LANE_ORDER)))
    ax.set_yticklabels(LANE_ORDER, color="#ffffff", fontsize=11, fontweight="bold")
    ax.set_ylim(-0.6, len(LANE_ORDER) - 0.4 + 0.5)

    ax.xaxis.set_major_locator(mdates.YearLocator(1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_minor_locator(mdates.MonthLocator(bymonth=[4, 7, 10]))
    ax.tick_params(colors="#8b949e", labelsize=9)

    ax.set_xlim(pd.Timestamp("1969-01-01"), pd.Timestamp("1978-03-01"))
    ax.grid(color="#ffffff", linestyle="--", linewidth=0.3, alpha=0.15, axis="x")

    # Titles and borders
    plt.suptitle("Apollo Seismic Activity Timeline (1969–1977)", color="#ffffff", fontsize=15, fontweight="bold", y=0.96)
    ax.set_title("Temporal Distribution of Classified Moonquakes and Lunar Impacts by Swimlane Track", color="#8b949e", fontsize=10, pad=8)
    ax.set_xlabel("Observation Year (UTC)", color="#c9d1d9", fontsize=10, labelpad=8)

    for spine in ax.spines.values():
        spine.set_color("#30363d")

    legend = ax.legend(
        loc="upper right",
        facecolor="#161b22",
        edgecolor="#30363d",
        labelcolor="#ffffff",
        fontsize=9,
        framealpha=0.85
    )

    plt.tight_layout()
    plt.savefig(TIMELINE_PNG, dpi=150, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close()
    print(f"  ✓ Saved Seismic Timeline (Deliverable 2b) → {TIMELINE_PNG}")
    return TIMELINE_PNG


def generate_readme(df: pd.DataFrame) -> str:
    """Generate a clean, structured README.md covering project overview, run steps, and metrics."""
    print("\n[Reporter] Generating project README.md (Deliverable 3)...")
    total_events = len(df)
    class_counts = df["predicted_type"].value_counts().to_dict()

    content = f"""# SeismicSense: Apollo Moonquake Map 2.0
> **NASA Space Apps Challenge**: Make a Moonquake Map 2.0  
> Cooperating Python ML agents, a FastAPI REST backend, and a React + Vite interactive Mission Control dashboard for classifying and mapping Apollo lunar seismic records (1969–1977).

---

## 1. Project Overview & Deliverables
This repository contains a full-stack ML & visualization solution for the Apollo Passive Seismic Experiment (PSE) catalog from NASA's Planetary Data System (PDS).

### Generated Deliverables (`outputs/`):
1. **Labeled Classification Results**: [`outputs/classified_events.csv`](outputs/classified_events.csv) — {total_events:,} labeled Apollo events with predicted classes, confidence scores, and train/test split flags.
2. **Unclassified Event Predictions**: [`outputs/unclassified_predictions.csv`](outputs/unclassified_predictions.csv) — Previously `unclassified` Apollo events labeled by our trained Random Forest.
3. **Trained Model**: [`outputs/model.joblib`](outputs/model.joblib) — Saved 200-tree balanced Random Forest model powering live inference.
4. **Global Moonquake Topo Map**: [`outputs/lunar_map.png`](outputs/lunar_map.png) — Dark-themed selenographic map with Apollo stations (`S12`, `S14`, `S15`, `S16`), topographic contours, and colored event markers.
5. **Seismic Timeline**: [`outputs/timeline.png`](outputs/timeline.png) — Chronological swimlane visualization across 1969–1977.
6. **Confusion Matrix**: [`outputs/confusion_matrix.png`](outputs/confusion_matrix.png) — Multi-class evaluation on the held-out nest-grouped test split.

---

## 2. How to Run
**Terminal 1 — FastAPI Backend (port 8000):**
```bat
.\\venv\\Scripts\\python.exe -m uvicorn backend.api:app --reload --port 8000
```

**Terminal 2 — React Frontend (port 5173):**
```bat
cd frontend
npm.cmd run dev
```
"""
    with open(README_MD, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"  ✓ Saved project README (Deliverable 3) → {README_MD}")
    return README_MD


def run() -> None:
    """Execute timeline generation and README compilation."""
    df = pd.read_csv(RESULTS_CSV)
    generate_timeline(df)
    generate_readme(df)


if __name__ == "__main__":
    run()
