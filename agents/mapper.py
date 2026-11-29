"""
mapper.py — Agent 4: Lunar Seismic Cartographer
------------------------------------------------
Generates a dark-themed global Moonquake Map (Deliverable 2a).
Overlays seismic event epicenters coloured by event type,
thin topographic contour lines extracted from lunar elevation,
and marks Apollo seismic stations with white triangles.

Jargon glossary:
- Selenographic coordinates: Latitude and longitude system centered on the Moon.
- Equirectangular projection: A standard map projection where latitude and longitude
  form a simple rectangular grid from -180° to +180° (X) and -90° to +90° (Y).
- Epicenter: The surface point directly above a subsurface moonquake source.
"""

import os
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Paths
BASE_DIR = os.path.dirname(__file__)
DATA_DIR = os.path.join(BASE_DIR, "..", "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "..", "outputs")
RESULTS_CSV = os.path.join(OUTPUT_DIR, "classified_events.csv")
MAP_PNG = os.path.join(OUTPUT_DIR, "lunar_map.png")
BASEMAP_JPG = os.path.join(DATA_DIR, "lola", "lroc_color_poles_1k.jpg")

# The 4 Apollo Passive Seismic Experiment (PSE) station locations
APOLLO_STATIONS = {
    "S12": (-3.010, -23.425),   # Apollo 12 (Oceanus Procellarum)
    "S14": (-3.644, -17.478),   # Apollo 14 (Fra Mauro)
    "S15": (26.134, 3.630),     # Apollo 15 (Hadley-Apennine)
    "S16": (-8.976, 15.499),    # Apollo 16 (Descartes Highlands)
}

# Distinct color scheme for event types
CLASS_COLORS = {
    "deep_MQ": "#00d2ff",     # Cyan / Electric Blue: Deep mantle moonquakes
    "shallow_MQ": "#ff3366",  # Vibrant Red/Pink: Energetic shallow crustal quakes
    "artificial": "#ffcc00",  # Bright Yellow: Deliberate spacecraft impacts
    "meteoroid": "#a855f7",   # Purple: Hypervelocity natural space debris
}


def run() -> str:
    """Generate and save the dark-themed lunar topographic moonquake map."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("\n[Mapper] Loading classified events...")
    df = pd.read_csv(RESULTS_CSV)

    # Filter to events with valid selenographic coordinates
    located_df = df[df["lat"].notna() & df["lon"].notna()].copy()
    print(f"  Total events plotted with coordinates: {len(located_df)}")

    # Initialize high-resolution 1920x1080 (16:9) figure in dark theme
    fig, ax = plt.subplots(figsize=(16, 9), facecolor="#090d16", dpi=150)
    ax.set_facecolor("#090d16")

    # Step 1: Render Lunar Basemap and Topographic Contour Lines
    if os.path.exists(BASEMAP_JPG):
        basemap = mpimg.imread(BASEMAP_JPG)
        # Convert RGB to greyscale luminosity to extract elevation/albedo contours
        if basemap.ndim == 3:
            grey_topo = 0.2989 * basemap[:, :, 0] + 0.5870 * basemap[:, :, 1] + 0.1140 * basemap[:, :, 2]
        else:
            grey_topo = basemap

        # Display darkened surface image as the lunar background
        ax.imshow(
            basemap,
            extent=[-180, 180, -90, 90],
            origin="upper",
            cmap="gray",
            alpha=0.35,
            aspect="auto"
        )

        # Draw thin, elegant topographic contour lines from lunar surface variations
        ny, nx = grey_topo.shape
        x_grid = np.linspace(-180, 180, nx)
        y_grid = np.linspace(90, -90, ny)  # top to bottom
        ax.contour(
            x_grid, y_grid, grey_topo,
            levels=10,
            colors="white",
            linewidths=0.35,
            alpha=0.25
        )

    # Step 2: Overlay Seismic Events (Coloured by predicted class, sized by amplitude)
    for etype, color in CLASS_COLORS.items():
        subset = located_df[located_df["predicted_type"] == etype]
        if subset.empty:
            continue

        # Point size scaled gently by ground motion amplitude (from log_amplitude)
        point_sizes = np.clip(np.expm1(subset["log_amplitude"].fillna(1.0)) * 1.5, 10, 80)

        ax.scatter(
            subset["lon"],
            subset["lat"],
            c=color,
            s=point_sizes,
            alpha=0.6,
            edgecolors="none",
            label=f"{etype} ({len(subset)} events)",
            zorder=3
        )

    # Step 3: Plot Apollo Network Stations (Distinct White Triangles)
    for st_name, (st_lat, st_lon) in APOLLO_STATIONS.items():
        ax.scatter(
            st_lon,
            st_lat,
            marker="^",
            c="#ffffff",
            s=120,
            edgecolors="#090d16",
            linewidths=1.2,
            zorder=5
        )
        ax.text(
            st_lon + 2.5,
            st_lat + 1.5,
            st_name,
            color="#ffffff",
            fontsize=10,
            fontweight="bold",
            zorder=6,
            bbox=dict(facecolor="#090d16", edgecolor="none", alpha=0.6, pad=1)
        )

    # Step 4: Map Styling, Grid, & Titles
    ax.set_xlim(-180, 180)
    ax.set_ylim(-90, 90)
    ax.set_xticks(np.arange(-180, 181, 60))
    ax.set_yticks(np.arange(-90, 91, 30))

    # Grid lines formatted cleanly
    ax.grid(color="#ffffff", linestyle="--", linewidth=0.4, alpha=0.2)
    ax.tick_params(colors="#8b949e", labelsize=9)

    ax.set_xlabel("Selenographic Longitude (°)", color="#c9d1d9", fontsize=11, labelpad=8)
    ax.set_ylabel("Selenographic Latitude (°)", color="#c9d1d9", fontsize=11, labelpad=8)

    # Title & Subtitle
    plt.suptitle("Apollo Moonquake Map 2.0 (SeismicSense)", color="#ffffff", fontsize=16, fontweight="bold", y=0.96)
    ax.set_title("Global Selenographic Distribution of Classified Lunar Seismic Events (1969–1977)", color="#8b949e", fontsize=11, pad=10)

    # Clean border styling
    for spine in ax.spines.values():
        spine.set_color("#30363d")

    # Legend formatted for dark mode
    legend = ax.legend(
        loc="lower left",
        facecolor="#161b22",
        edgecolor="#30363d",
        labelcolor="#ffffff",
        fontsize=9,
        framealpha=0.85
    )
    legend.get_title().set_color("#ffffff")

    plt.tight_layout()
    plt.savefig(MAP_PNG, dpi=150, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close()

    print(f"  ✓ Saved Moonquake Map (Deliverable 2a) → {MAP_PNG}")
    return MAP_PNG


if __name__ == "__main__":
    run()
