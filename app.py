"""Streamlit application for cyclone pattern exploration and prediction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.cluster.hierarchy import dendrogram

from analysis import FEATURES, LINKAGES, SATELLITE_FEATURES, cluster, feature_columns, prediction_for_event


ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "data" / "cyclone_observations.csv"

st.set_page_config(page_title="Cyclone Lab | SIH26070", page_icon="🌀", layout="wide",
                   initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
:root { --navy:#071521; --panel:#102332; --ink:#e9f4f5; --muted:#a8bec4; --teal:#37d9c4; --blue:#65baff; --coral:#ff856e; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp { background: radial-gradient(ellipse at 78% 4%, #103b48 0, transparent 35%), linear-gradient(145deg,#071521 0%,#081b28 52%,#0a2431 100%); color:var(--ink); }
[data-testid="stHeader"] { background:rgba(7,21,33,.7); }
[data-testid="stSidebar"] { background:linear-gradient(180deg,#091b28,#0c2634); border-right:1px solid #25414b; }
[data-testid="stSidebar"] * { color:#e8f2f3; }
h1,h2,h3 { font-family:'Space Grotesk',sans-serif !important; letter-spacing:-.035em; }
h1 { font-size:2.55rem !important; line-height:1.08 !important; }
h2 { font-size:1.65rem !important; }
.eyebrow { color:var(--teal); text-transform:uppercase; font-size:.72rem; font-weight:700; letter-spacing:.18em; }
.hero { padding:1.2rem 0 1rem; border-bottom:1px solid #25414b; margin-bottom:1.3rem; }
.hero p { color:#b7cbd0; font-size:1rem; max-width:800px; }
.metric { background:linear-gradient(145deg,rgba(17,43,57,.92),rgba(10,30,42,.92)); border:1px solid #25434d; border-radius:15px; padding:17px 19px; min-height:96px; }
.metric-label { color:#9fb8bf; font-size:.76rem; text-transform:uppercase; letter-spacing:.10em; }
.metric-value { color:#f4fbfb; font-family:'Space Grotesk',sans-serif; font-size:1.55rem; font-weight:700; margin-top:8px; }
.metric-note { color:#8fa9b2; font-size:.75rem; margin-top:3px; }
.section-note { color:#a8bec4; margin-top:-.4rem; font-size:.91rem; }
.source-note { border-left:3px solid var(--teal); padding:.55rem .85rem; color:#b7cbd0; background:rgba(14,43,53,.55); border-radius:0 8px 8px 0; }
.stButton>button, .stFormSubmitButton>button { background:linear-gradient(90deg,#2dd3bc,#6ee1d1); color:#07202b; border:0; border-radius:9px; font-weight:700; padding:.55rem 1rem; }
.stButton>button:hover, .stFormSubmitButton>button:hover { background:#9af0e5; color:#07202b; }
.stTabs [data-baseweb="tab-list"] { gap:1.1rem; border-bottom:1px solid #25414b; }
.stTabs [data-baseweb="tab"] { color:#aac0c6; padding:.6rem .1rem; }
.stTabs [aria-selected="true"] { color:#52e0cf !important; border-bottom-color:#52e0cf !important; }
.stDataFrame, [data-testid="stMetric"] { color:#102332; }
</style>
""", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def load_default_data() -> pd.DataFrame:
    return pd.read_csv(DATA_FILE)


@st.cache_data(show_spinner=False)
def run_all_linkages(data: pd.DataFrame, k: int) -> dict:
    return {method: cluster(data, method, k) for method in LINKAGES}


def metric_block(label: str, value: str, note: str = "") -> None:
    st.markdown(f'<div class="metric"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>', unsafe_allow_html=True)


def read_upload(uploaded) -> pd.DataFrame:
    try:
        frame = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Could not read this CSV: {exc}")
        st.stop()
    missing = [name for name in FEATURES if name not in frame.columns]
    if missing:
        st.error("This file is missing required feature columns: " + ", ".join(missing))
        st.stop()
    return frame


with st.sidebar:
    st.markdown('<div class="eyebrow">SIH26070 · Research prototype</div>', unsafe_allow_html=True)
    st.title("Cyclone Lab")
    st.caption("Pattern clustering from best-track observations")
    st.markdown("---")
    source_choice = st.radio("Data source", ["Kaggle cohort · 1851–2014", "Upload your own CSV"], index=0)
    uploaded_file = st.file_uploader("Cyclone feature table", type=["csv"], disabled=source_choice.startswith("Kaggle"))
    if source_choice.startswith("Kaggle"):
        source_frame = load_default_data()
    elif uploaded_file is not None:
        source_frame = read_upload(uploaded_file)
    else:
        st.info("Upload a CSV to continue. The required columns are listed in Data notes.")
        st.stop()

    if "year" in source_frame.columns:
        year_min = int(pd.to_numeric(source_frame["year"], errors="coerce").min())
        year_max = int(pd.to_numeric(source_frame["year"], errors="coerce").max())
        selected_years = st.slider("Observation years", min_value=year_min, max_value=year_max,
                                   value=(year_min, year_max), step=1)
        source_frame = source_frame[pd.to_numeric(source_frame["year"], errors="coerce").between(*selected_years)].copy()

    st.markdown("---")
    st.markdown("**Clustering setup**")
    n_clusters = st.slider("Number of clusters", min_value=2, max_value=10, value=5)
    sample_max = min(5000, len(source_frame))
    sample_min = min(2000, sample_max)
    default_sample = sample_min + ((min(2500, sample_max) - sample_min) // 500) * 500
    sample_size = st.slider("Rows used for clustering", min_value=sample_min, max_value=sample_max,
                             value=default_sample, step=500 if sample_max >= 2500 else 1,
                             help="A fixed random sample keeps hierarchical clustering responsive. The full selected cohort remains available in the table and summary.")
    detail_linkage = st.selectbox("Detailed cluster view", ["ward", "complete", "average"], index=0,
                                  format_func=lambda v: v.title())
    st.caption("Clustering sample seed: 42")


if len(source_frame) < 3:
    st.error("Choose a date range or upload a file with at least three observations.")
    st.stop()

if sample_size > len(source_frame):
    sample_size = len(source_frame)
analysis_frame = source_frame.sample(n=sample_size, random_state=42).reset_index(drop=True)
usable_rows = analysis_frame[FEATURES].apply(pd.to_numeric, errors="coerce").notna().any(axis=1)
analysis_frame = analysis_frame.loc[usable_rows].reset_index(drop=True)
if len(analysis_frame) < max(3, n_clusters):
    st.error("There are too few usable rows for this cluster count. Expand the year range or upload more observations.")
    st.stop()

try:
    with st.spinner("Comparing hierarchical linkage methods…"):
        linkage_results = run_all_linkages(analysis_frame, n_clusters)
        comparison = pd.DataFrame([
            {"linkage": method.title(), "silhouette": result.scores["silhouette"],
             "ARI vs best-track group": result.scores.get("ari", np.nan),
             "NMI vs best-track group": result.scores.get("nmi", np.nan)}
            for method, result in linkage_results.items()
        ])
except Exception as exc:
    st.error(f"Clustering could not run: {exc}")
    st.stop()

selected_result = linkage_results[detail_linkage]
detail_frame = analysis_frame.copy()
detail_frame["cluster"] = selected_result.labels.astype(str)

st.markdown('<div class="hero"><div class="eyebrow">Tropical cyclone pattern classification</div><h1>Find the shapes inside the storm tracks</h1><p>Explore recurring intensity and structure patterns, compare three hierarchical linkage methods, and test how a new observation fits the discovered groups.</p></div>', unsafe_allow_html=True)

if source_choice.startswith("Kaggle"):
    source_blurb = "Kaggle cohort reference: NOAA Hurricanes and Typhoons, 1851–2014. The bundled observations are prepared from the matching upstream NHC HURDAT2 archive."
else:
    source_blurb = "Uploaded dataset. Confirm its units, basin coverage, and label definitions before interpreting the results."
st.markdown(f'<div class="source-note">{source_blurb}</div>', unsafe_allow_html=True)
st.write("")

years_text = "1851–2014"
if "year" in source_frame.columns and not source_frame.empty:
    years_text = f"{int(source_frame.year.min())}–{int(source_frame.year.max())}"
with st.container():
    top = st.columns(4, gap="medium")
    with top[0]: metric_block("Dataset observations", f"{len(source_frame):,}", f"selected cohort · {years_text}")
    with top[1]: metric_block("Analysis sample", f"{len(analysis_frame):,}", "reproducible random sample")
    with top[2]: metric_block("Clusters", str(n_clusters), f"{detail_linkage.title()} linkage")
    with top[3]: metric_block("Feature dimensions", str(len(feature_columns(analysis_frame))), "standardized before clustering")

overview_tab, clusters_tab, validation_tab, prediction_tab, data_tab = st.tabs(
    ["Overview", "Cluster patterns", "Label validation", "Prediction area", "Data notes"])

with overview_tab:
    st.subheader("Linkage comparison")
    st.markdown('<div class="section-note">Silhouette measures within-sample separation. ARI and NMI compare unsupervised clusters with the best-track intensity group when labels are present.</div>', unsafe_allow_html=True)
    left, right = st.columns([1.15, 1], gap="large")
    with left:
        chart = px.bar(comparison.melt(id_vars="linkage", value_vars=["silhouette", "ARI vs best-track group", "NMI vs best-track group"],
                                       var_name="measure", value_name="score"), x="linkage", y="score", color="measure",
                       barmode="group", color_discrete_sequence=["#37d9c4", "#65baff", "#ff856e"],
                       labels={"linkage":"Linkage method", "score":"Score", "measure":"Metric"})
        chart.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(8,27,40,.35)",
                            margin=dict(l=8,r=8,t=18,b=8), legend_title_text="", height=340)
        st.plotly_chart(chart, use_container_width=True)
    with right:
        st.markdown("#### Score table")
        st.dataframe(comparison.style.format({"silhouette":"{:.3f}", "ARI vs best-track group":"{:.3f}", "NMI vs best-track group":"{:.3f}"}, na_rep="—"),
                     use_container_width=True, hide_index=True)
        st.markdown("#### What to look for")
        best = comparison.sort_values("silhouette", ascending=False).iloc[0]
        st.write(f"**{best['linkage']}** has the highest silhouette score in this sample ({best['silhouette']:.3f}). Compare that with category alignment and whether the resulting groups make meteorological sense.")
        st.caption("Scores depend on the chosen years, sample, features, and cluster count. They are not forecast accuracy.")
    st.subheader("Dendrogram · final merges")
    tree = dendrogram(selected_result.matrix, truncate_mode="lastp", p=24, no_plot=True)
    tree_plot = go.Figure()
    for xs, ys, branch_color in zip(tree["icoord"], tree["dcoord"], tree["color_list"]):
        color = {"C0":"#37d9c4", "C1":"#65baff", "C2":"#ff856e"}.get(branch_color, "#72909a")
        tree_plot.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line={"color":color,"width":1.6},
                                       hoverinfo="skip", showlegend=False))
    tree_plot.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(8,27,40,.35)",
                            margin=dict(l=8,r=8,t=12,b=8), height=330,
                            xaxis_title="Leaf group (truncated view)", yaxis_title="Merge distance")
    st.plotly_chart(tree_plot, use_container_width=True)
    st.subheader("Feature profile in the selected linkage")
    active_features = selected_result.feature_names
    means = detail_frame.groupby("cluster")[active_features].mean(numeric_only=True).reset_index()
    means["cluster_id"] = means["cluster"].astype(int)
    profile = px.parallel_coordinates(means, color="cluster_id", color_continuous_scale=[[0,"#37d9c4"],[.5,"#65baff"],[1,"#ff856e"]],
                                      dimensions=FEATURES, labels={c:c.replace("_"," ") for c in FEATURES})
    profile.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(8,27,40,.35)",
                          margin=dict(l=25,r=20,t=15,b=15), height=370, coloraxis_showscale=False)
    st.plotly_chart(profile, use_container_width=True)

with clusters_tab:
    st.subheader(f"Cluster patterns · {detail_linkage.title()} linkage")
    st.markdown('<div class="section-note">Each point is a sampled six-hourly best-track observation. The chart highlights how wind and pressure vary across groups.</div>', unsafe_allow_html=True)
    if "best_track_group" in detail_frame:
        color_by = st.radio("Color points by", ["cluster", "best_track_group"], horizontal=True,
                            format_func=lambda v: "Discovered cluster" if v == "cluster" else "Best-track intensity group")
    else:
        color_by = "cluster"
    points = px.scatter(detail_frame, x="min_pressure_mb", y="max_wind_kt", color=color_by,
                        hover_data=[c for c in ["storm_name", "date_time_utc", "latitude", "longitude", "status", "cluster"] if c in detail_frame],
                        color_discrete_sequence=["#37d9c4","#65baff","#ff856e","#f4cd73","#bc8eff","#92d7ff"],
                        labels={"min_pressure_mb":"Minimum central pressure (mb)", "max_wind_kt":"Maximum wind (kt)",
                                "best_track_group":"Best-track group"})
    points.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(8,27,40,.35)",
                         margin=dict(l=8,r=8,t=18,b=8), height=480, legend_title_text="")
    st.plotly_chart(points, use_container_width=True)
    cluster_summary = detail_frame.groupby("cluster").agg(
        observations=("cluster", "size"), mean_wind_kt=("max_wind_kt", "mean"),
        mean_pressure_mb=("min_pressure_mb", "mean"), mean_speed_kmh=("storm_speed_kmh", "mean"),
        mean_r34_nm=("r34_mean_nm", "mean")).reset_index()
    st.dataframe(cluster_summary.style.format({"mean_wind_kt":"{:.1f}", "mean_pressure_mb":"{:.1f}",
                                                "mean_speed_kmh":"{:.1f}", "mean_r34_nm":"{:.1f}"}, na_rep="—"),
                 use_container_width=True, hide_index=True)
    if "latitude" in detail_frame and "longitude" in detail_frame:
        st.subheader("Observation locations")
        geo = px.scatter_geo(detail_frame, lat="latitude", lon="longitude", color="cluster",
                             hover_name="storm_name" if "storm_name" in detail_frame else None,
                             projection="natural earth", color_discrete_sequence=["#37d9c4","#65baff","#ff856e","#f4cd73","#bc8eff","#92d7ff"])
        geo.update_geos(showland=True, landcolor="#183240", showocean=True, oceancolor="#091c29",
                        showcountries=True, countrycolor="#294651", showcoastlines=True, coastlinecolor="#42606b")
        geo.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", margin=dict(l=0,r=0,t=12,b=0), height=450)
        st.plotly_chart(geo, use_container_width=True)

with validation_tab:
    st.subheader("Cluster alignment with best-track intensity")
    if "best_track_group" not in detail_frame:
        st.warning("The uploaded CSV has no `best_track_group` column. Clustering still works; label validation needs a reference label for each observation.")
    else:
        left, right = st.columns([1.1, .9], gap="large")
        with left:
            matrix = pd.crosstab(detail_frame["best_track_group"], detail_frame["cluster"], normalize="index")
            heat = px.imshow(matrix, text_auto=".0%", aspect="auto", color_continuous_scale=[[0,"#102332"],[.5,"#277f83"],[1,"#70e7d4"]],
                             labels=dict(x="Discovered cluster", y="Best-track intensity group", color="Within-group share"))
            heat.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(8,27,40,.35)",
                               margin=dict(l=8,r=8,t=18,b=8), height=430)
            st.plotly_chart(heat, use_container_width=True)
        with right:
            score = selected_result.scores
            metric_block("Adjusted Rand index", f"{score.get('ari', float('nan')):.3f}" if "ari" in score else "—", "agreement adjusted for chance")
            st.write("")
            metric_block("Normalized mutual information", f"{score.get('nmi', float('nan')):.3f}" if "nmi" in score else "—", "shared information between labels and clusters")
            st.markdown("#### Interpretation")
            st.write("These scores describe whether clusters separate the available best-track groups. They do not prove that the clusters represent independent satellite morphology. The label is derived from expert-reviewed storm status and wind thresholds; wind is also one clustering feature, so the comparison has some built-in dependence.")

with prediction_tab:
    st.subheader("Place a new observation into the pattern map")
    st.markdown('<div class="section-note">The prototype assigns the observation to its nearest standardized cluster centroid. It then reports the most common best-track group in that cluster.</div>', unsafe_allow_html=True)
    st.warning("Exploratory estimate only. This is not an operational storm forecast or a substitute for meteorologist guidance.")
    with st.form("cyclone_prediction"):
        a, b, c, d = st.columns(4)
        input_values = {}
        with a:
            input_values["max_wind_kt"] = st.number_input("Maximum wind (kt)", 0.0, 200.0, 70.0, 1.0)
            input_values["min_pressure_mb"] = st.number_input("Central pressure (mb)", 850.0, 1030.0, 980.0, 1.0)
        with b:
            input_values["latitude"] = st.number_input("Latitude (°)", -60.0, 70.0, 20.0, .5)
            input_values["longitude"] = st.number_input("Longitude (°)", -180.0, 180.0, -65.0, .5)
        with c:
            input_values["storm_speed_kmh"] = st.number_input("Translation speed (km/h)", 0.0, 100.0, 18.0, 1.0)
            input_values["wind_change_6h_kt"] = st.number_input("Wind change over 6 h (kt)", -100.0, 100.0, 0.0, 1.0)
        with d:
            input_values["pressure_change_6h_mb"] = st.number_input("Pressure change over 6 h (mb)", -100.0, 100.0, 0.0, 1.0)
            input_values["r34_mean_nm"] = st.number_input("Mean 34-kt wind radius (nm)", 0.0, 1000.0, 100.0, 5.0)
        optional_features = [name for name in SATELLITE_FEATURES if name in analysis_frame.columns]
        if optional_features:
            st.markdown("**Optional satellite descriptors**")
            satellite_inputs = st.columns(len(optional_features))
            limits = {
                "cold_cloud_fraction": (0.0, 1.0, 0.45, 0.01),
                "deep_convection_fraction": (0.0, 1.0, 0.2, 0.01),
                "eye_warm_contrast_k": (-100.0, 100.0, 20.0, 1.0),
                "radial_symmetry_score": (0.0, 1.0, 0.6, 0.01),
            }
            for col, name in zip(satellite_inputs, optional_features):
                low, high, default, step = limits[name]
                with col:
                    input_values[name] = st.number_input(name.replace("_", " ").title(), low, high, default, step)
        submitted = st.form_submit_button("Estimate cluster and group")
    if submitted:
        try:
            pred = prediction_for_event(analysis_frame, detail_linkage, n_clusters, input_values)
            r1, r2, r3 = st.columns(3)
            with r1: metric_block("Estimated cluster", f"Cluster {pred['cluster']}", f"{detail_linkage.title()} linkage")
            with r2: metric_block("Most common group", pred["estimated_group"] or "Unavailable", "best-track group in this cluster")
            with r3: metric_block("Cluster label share", f"{pred['cluster_label_share']:.0%}" if pred["cluster_label_share"] is not None else "—", "share of sampled rows in assigned cluster")
            st.caption(f"Scaled distance to nearest cluster centre: {pred['scaled_distance']:.2f}. Treat this as an exploratory similarity score, not a calibrated probability.")
        except Exception as exc:
            st.error(f"Prediction could not be generated: {exc}")

with data_tab:
    st.subheader("Feature table and definitions")
    st.markdown("The bundled data contains six-hourly Atlantic track observations from the 1851–2014 Kaggle cohort. Wind radii were not routinely available in older records, so missing values are median-imputed for clustering.")
    definitions = pd.DataFrame([
        ("max_wind_kt", "Maximum sustained wind", "knots", "NHC best-track record"),
        ("min_pressure_mb", "Minimum central pressure", "millibars", "NHC best-track record"),
        ("latitude", "Storm centre latitude", "degrees", "NHC best-track position"),
        ("longitude", "Storm centre longitude", "degrees", "NHC best-track position"),
        ("storm_speed_kmh", "Translation speed since prior record", "km/h", "Derived from consecutive positions and times"),
        ("wind_change_6h_kt", "Wind change normalized to six hours", "knots / 6 h", "Derived from consecutive records"),
        ("pressure_change_6h_mb", "Pressure change normalized to six hours", "mb / 6 h", "Derived from consecutive records"),
        ("r34_mean_nm", "Mean 34-kt wind radius across quadrants", "nautical miles", "NHC wind-radii fields where available; structural proxy"),
        ("best_track_group", "Intensity reference group", "category label", "Derived from NHC storm status and Saffir–Simpson wind thresholds"),
        ("cold_cloud_fraction", "Fraction of image pixels at or below 235 K", "0–1", "Optional IR satellite descriptor from satellite_features.py"),
        ("deep_convection_fraction", "Fraction of image pixels at or below 210 K", "0–1", "Optional IR satellite descriptor from satellite_features.py"),
        ("eye_warm_contrast_k", "Mean core temperature minus surrounding annulus mean", "kelvin", "Optional IR satellite descriptor from satellite_features.py"),
        ("radial_symmetry_score", "Similarity of cold-cloud fraction across eight sectors", "0–1", "Optional IR satellite descriptor from satellite_features.py"),
    ], columns=["Column", "Meaning", "Unit", "Origin"])
    st.dataframe(definitions, use_container_width=True, hide_index=True)
    st.markdown("#### Sample rows")
    st.dataframe(source_frame.head(100), use_container_width=True, hide_index=True)
    st.download_button("Download selected cohort as CSV", source_frame.to_csv(index=False).encode("utf-8"),
                       file_name="cyclone_observations.csv", mime="text/csv")
    st.markdown("#### Satellite feature extension")
    st.write("This HURDAT2 cohort does not contain cloud image pixels. The optional `satellite_features.py` module extracts four descriptors from storm-centred infrared brightness-temperature arrays. Join those outputs to an uploaded CSV by event ID and observation time; when their columns are present, the app includes them in clustering and prediction.")

st.markdown("---")
st.caption("Cyclone Lab · SIH26070 · Best-track research prototype · Cluster and category estimates are exploratory.")

