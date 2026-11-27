"""Clustering and validation functions for cyclone observation features."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "max_wind_kt",
    "min_pressure_mb",
    "latitude",
    "longitude",
    "storm_speed_kmh",
    "wind_change_6h_kt",
    "pressure_change_6h_mb",
    "r34_mean_nm",
]
SATELLITE_FEATURES = [
    "cold_cloud_fraction",
    "deep_convection_fraction",
    "eye_warm_contrast_k",
    "radial_symmetry_score",
]
LINKAGES = ["ward", "complete", "average"]


@dataclass
class ClusterResult:
    labels: np.ndarray
    scaled: np.ndarray
    scaler: StandardScaler
    matrix: np.ndarray
    scores: dict[str, float]
    feature_names: list[str]


def feature_columns(frame: pd.DataFrame) -> list[str]:
    """Use the core best-track fields and any optional satellite descriptors present."""
    return FEATURES + [name for name in SATELLITE_FEATURES if name in frame.columns]


def prepare_features(frame: pd.DataFrame, columns: list[str] | None = None) -> tuple[pd.DataFrame, StandardScaler, np.ndarray]:
    """Coerce, median-impute, and standardize the required numeric features."""
    columns = columns or feature_columns(frame)
    missing = [name for name in FEATURES if name not in frame.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))

    values = frame[columns].apply(pd.to_numeric, errors="coerce")
    values = values.replace([np.inf, -np.inf], np.nan)
    usable = values.dropna(how="all")
    if len(usable) < 3:
        raise ValueError("At least three rows with usable feature data are required.")
    usable = usable.fillna(usable.median()).fillna(0)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(usable)
    return usable, scaler, scaled


def cluster(frame: pd.DataFrame, method: str = "ward", n_clusters: int = 5) -> ClusterResult:
    if method not in LINKAGES:
        raise ValueError(f"Linkage must be one of {LINKAGES}.")
    if len(frame) > 5000:
        raise ValueError("Agglomerative clustering is quadratic in the observation count. Sample to 5,000 rows or fewer before fitting.")
    if not 2 <= n_clusters < len(frame):
        raise ValueError("Cluster count must be at least 2 and smaller than the row count.")

    names = feature_columns(frame)
    usable, scaler, scaled = prepare_features(frame, names)
    tree = linkage(scaled, method=method, metric="euclidean")
    labels = fcluster(tree, t=n_clusters, criterion="maxclust")
    scores = {"silhouette": float(silhouette_score(scaled, labels))}

    if "best_track_group" in frame.columns:
        target = frame.loc[usable.index, "best_track_group"].astype(str)
        valid = target.notna() & (target.str.lower() != "nan")
        if valid.sum() > 1 and target[valid].nunique() > 1:
            scores["ari"] = float(adjusted_rand_score(target[valid], labels[valid.to_numpy()]))
            scores["nmi"] = float(normalized_mutual_info_score(target[valid], labels[valid.to_numpy()]))

    return ClusterResult(labels=labels, scaled=scaled, scaler=scaler, matrix=tree, scores=scores, feature_names=names)


def compare_linkages(frame: pd.DataFrame, n_clusters: int = 5) -> pd.DataFrame:
    rows = []
    for method in LINKAGES:
        result = cluster(frame, method, n_clusters)
        rows.append({"linkage": method.title(), "silhouette": result.scores["silhouette"],
                     "ARI vs best-track group": result.scores.get("ari", np.nan),
                     "NMI vs best-track group": result.scores.get("nmi", np.nan)})
    return pd.DataFrame(rows)


def prediction_for_event(frame: pd.DataFrame, method: str, n_clusters: int, values: dict[str, float]) -> dict:
    """Assign a new row to its nearest cluster centroid and return that cluster's modal label."""
    result = cluster(frame, method, n_clusters)
    names = result.feature_names
    new = pd.DataFrame([{name: values.get(name, np.nan) for name in names}])
    new = new.apply(pd.to_numeric, errors="coerce")
    train_values = frame[names].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    medians = train_values.median().fillna(0)
    new = new.fillna(medians).fillna(0)
    point = result.scaler.transform(new[names])

    centroids = np.vstack([result.scaled[result.labels == label].mean(axis=0) for label in np.unique(result.labels)])
    cluster_ids = np.unique(result.labels)
    distances = np.linalg.norm(centroids - point, axis=1)
    chosen = int(cluster_ids[int(np.argmin(distances))])

    modal_group = None
    confidence = None
    if "best_track_group" in frame.columns:
        assigned = frame.iloc[np.flatnonzero(result.labels == chosen)]
        categories = assigned["best_track_group"].dropna().astype(str)
        categories = categories[categories.str.lower() != "nan"]
        if not categories.empty:
            counts = categories.value_counts()
            modal_group = str(counts.index[0])
            confidence = float(counts.iloc[0] / counts.sum())

    return {"cluster": chosen, "estimated_group": modal_group, "cluster_label_share": confidence,
            "scaled_distance": float(np.min(distances)), "result": result}

