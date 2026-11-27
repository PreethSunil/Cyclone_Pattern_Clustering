"""Cloud-structure descriptors from a storm-centred infrared temperature grid.

This optional extractor expects a 2-D array of calibrated infrared brightness
temperatures in kelvin, already cropped and centred on a cyclone. The bundled
Kaggle/HURDAT2 cohort does not include satellite arrays; join extracted rows to
track observations by event_id and date_time_utc before clustering.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def extract_cloud_features(brightness_temperature_k: np.ndarray) -> dict[str, float]:
    """Return simple cloud-top, convection, eye-contrast, and symmetry features."""
    grid = np.asarray(brightness_temperature_k, dtype=float)
    if grid.ndim != 2 or min(grid.shape) < 5:
        raise ValueError("Expected a storm-centred 2-D infrared grid at least 5×5 pixels wide.")

    valid = np.isfinite(grid) & (grid >= 150.0) & (grid <= 330.0)
    if valid.mean() < 0.5:
        raise ValueError("Fewer than half of the grid cells contain plausible brightness temperatures (150–330 K).")

    rows, cols = np.indices(grid.shape)
    cy, cx = (np.array(grid.shape, dtype=float) - 1) / 2
    radius = np.sqrt(((rows - cy) / max(cy, 1)) ** 2 + ((cols - cx) / max(cx, 1)) ** 2)
    cold = grid <= 235.0
    deep = grid <= 210.0

    cold_cloud_fraction = float(cold[valid].mean())
    deep_convection_fraction = float(deep[valid].mean())
    core = valid & (radius <= 0.16)
    surrounding = valid & (radius >= 0.16) & (radius <= 0.48)
    if core.any() and surrounding.any():
        eye_warm_contrast_k = float(np.nanmean(grid[core]) - np.nanmean(grid[surrounding]))
    else:
        eye_warm_contrast_k = float("nan")

    annulus = valid & (radius >= 0.12) & (radius <= 0.85)
    angle = np.arctan2(rows - cy, cols - cx)
    sector_fractions = []
    for sector in range(8):
        low, high = -np.pi + sector * np.pi / 4, -np.pi + (sector + 1) * np.pi / 4
        selection = annulus & (angle >= low) & (angle < high)
        if selection.any():
            sector_fractions.append(float((grid[selection] <= 235.0).mean()))
    if len(sector_fractions) >= 4:
        mean_fraction = float(np.mean(sector_fractions))
        spread = float(np.std(sector_fractions))
        radial_symmetry_score = float(np.clip(1.0 - spread / max(mean_fraction, 0.05), 0.0, 1.0))
    else:
        radial_symmetry_score = float("nan")

    return {
        "cold_cloud_fraction": cold_cloud_fraction,
        "deep_convection_fraction": deep_convection_fraction,
        "eye_warm_contrast_k": eye_warm_contrast_k,
        "radial_symmetry_score": radial_symmetry_score,
    }


def join_cloud_features(track: pd.DataFrame, cloud_features: pd.DataFrame, tolerance: str = "1h") -> pd.DataFrame:
    """Join extracted image descriptors to the nearest track fix for the same storm."""
    keys = {"event_id", "date_time_utc"}
    if not keys.issubset(track.columns) or not keys.issubset(cloud_features.columns):
        raise ValueError("Both tables need event_id and date_time_utc columns.")
    missing = [name for name in ["cold_cloud_fraction", "deep_convection_fraction", "eye_warm_contrast_k", "radial_symmetry_score"]
               if name not in cloud_features.columns]
    if missing:
        raise ValueError("Cloud feature table is missing: " + ", ".join(missing))

    left = track.copy()
    right = cloud_features[["event_id", "date_time_utc", "cold_cloud_fraction", "deep_convection_fraction",
                            "eye_warm_contrast_k", "radial_symmetry_score"]].copy()
    left["date_time_utc"] = pd.to_datetime(left["date_time_utc"], utc=True, errors="coerce")
    right["date_time_utc"] = pd.to_datetime(right["date_time_utc"], utc=True, errors="coerce")
    left = left.dropna(subset=["date_time_utc"]).sort_values("date_time_utc")
    right = right.dropna(subset=["date_time_utc"]).sort_values("date_time_utc")
    return pd.merge_asof(left, right, on="date_time_utc", by="event_id", direction="nearest",
                         tolerance=pd.Timedelta(tolerance), suffixes=("", "_satellite"))
