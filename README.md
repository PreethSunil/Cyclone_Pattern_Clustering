# Tropical Cyclone Pattern Clustering (SIH26070)

An end-to-end prototype for grouping tropical cyclone observations with agglomerative hierarchical clustering and checking those groups against best-track intensity labels.

## Data source and scope

The project follows Kaggle's **Hurricanes and Typhoons, 1851–2014** dataset by NOAA (`noaa/hurricane-database`, CC0), whose underlying source is the NHC HURDAT2 best-track archive. Kaggle requires sign-in for its dataset download endpoint in this environment, so `data/cyclone_observations.csv` was prepared from the matching NHC HURDAT2 Atlantic archive and limited to 1851–2014. The bundled file contains **49,301 track observations**. `data/source_attribution.txt` records the exact source and URL.

The Kaggle/NHC best-track file contains position, wind, pressure, storm status, and (in recent years) wind-radius measurements. It does not include satellite image pixels or cloud morphology features. The optional `satellite_features.py` extractor can turn storm-centred infrared brightness-temperature arrays into cloud descriptors; those descriptors can be joined by storm ID and timestamp when satellite data are available.

## Workflow

1. `prepare_data.py` parses the included HURDAT2 source and writes an observation-level CSV with derived motion, six-hour intensity changes, mean 34-kt wind radius, and a best-track intensity group. It reproduces the bundled CSV.
2. `satellite_features.py` can derive optional cloud descriptors from a storm-centred infrared brightness-temperature array: cold-cloud fraction, deep-convection fraction, eye-warm contrast and radial symmetry. These columns are included automatically by the clustering code when supplied in an uploaded feature table.
3. `analysis.py` imputes missing values, standardizes numerical features, compares Ward, complete, and average linkage, and reports silhouette score plus adjusted Rand index and normalized mutual information against the intensity group.
4. `app.py` exposes the same pipeline in Streamlit, including CSV upload, linkage comparison, validation plots, and an interactive prediction form.

The group-to-category result in the prediction tab is an exploratory nearest-centroid estimate followed by the most common best-track intensity group in that cluster. It is not a trained operational forecast. Category validation is descriptive because wind and pressure are part of the clustering features and also inform the label. Agglomerative clustering is quadratic in sample size; the app caps the clustering sample at 5,000 rows while retaining all selected observations for summaries and download.

## Run locally

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The bundled CSV is used on launch. Uploads need these numeric columns: `max_wind_kt`, `min_pressure_mb`, `latitude`, `longitude`, `storm_speed_kmh`, `wind_change_6h_kt`, `pressure_change_6h_mb`, `r34_mean_nm`. A `best_track_group` column is optional; the app will still cluster without it, but it cannot compute label-based validation. Optional satellite columns are `cold_cloud_fraction`, `deep_convection_fraction`, `eye_warm_contrast_k`, and `radial_symmetry_score`.

## Project files

- `data/cyclone_observations.csv` — prepared observation-level dataset (1851–2014)
- `data/source_attribution.txt` — Kaggle dataset and upstream source details
- `source/hurdat2_atlantic_1851_2025.txt` — upstream HURDAT2 file used to prepare the fixed 1851–2014 cohort
- `prepare_data.py` — reproducible raw-to-feature pipeline
- `analysis.py` — reusable clustering and evaluation functions
- `satellite_features.py` — optional cloud descriptors from infrared temperature arrays
- `app.py` — Streamlit interface
- `requirements.txt` — runtime dependencies

