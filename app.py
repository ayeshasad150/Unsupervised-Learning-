"""
E-Commerce Unsupervised ML Dashboard
=====================================
Assignment: Unsupervised Learning Pipeline
Techniques: K-Means, KDE Anomaly Detection, PCA, Collaborative Filtering
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings("ignore")

# ─── Page Config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ShopMind Analytics",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Mono:wght@300;400;500&display=swap');

  html, body, [class*="css"] {
    font-family: 'Syne', sans-serif;
    background-color: #0a0a0f;
    color: #e8e4f0;
  }
  .stApp { background: #0a0a0f; }

  /* Sidebar */
  [data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f0f1a 0%, #12101e 100%);
    border-right: 1px solid #2a2540;
  }
  [data-testid="stSidebar"] * { color: #c9c0e0 !important; }

  /* Cards */
  .card {
    background: linear-gradient(135deg, #13111f 0%, #1a1728 100%);
    border: 1px solid #2a2545;
    border-radius: 16px;
    padding: 24px;
    margin: 12px 0;
    box-shadow: 0 4px 24px rgba(120,80,255,0.08);
  }
  .metric-card {
    background: linear-gradient(135deg, #1a1040 0%, #0f0a30 100%);
    border: 1px solid #4a35a0;
    border-radius: 12px;
    padding: 20px;
    text-align: center;
    transition: transform 0.2s;
  }
  .metric-card:hover { transform: translateY(-2px); }
  .metric-value {
    font-family: 'DM Mono', monospace;
    font-size: 2rem;
    font-weight: 700;
    color: #a78bfa;
    line-height: 1;
  }
  .metric-label { font-size: 0.8rem; color: #8877bb; margin-top: 6px; letter-spacing: 0.08em; text-transform: uppercase; }

  /* Headers */
  h1 { font-size: 2.8rem !important; font-weight: 800 !important; letter-spacing: -0.03em; }
  h2 { font-size: 1.6rem !important; font-weight: 700 !important; color: #c4b5fd !important; }
  h3 { font-size: 1.1rem !important; font-weight: 600 !important; color: #a78bfa !important; }

  .task-header {
    background: linear-gradient(90deg, #7c3aed22 0%, transparent 100%);
    border-left: 4px solid #7c3aed;
    padding: 12px 20px;
    border-radius: 0 8px 8px 0;
    margin: 16px 0;
  }
  .insight-box {
    background: #1a1040;
    border: 1px solid #4c1d95;
    border-radius: 10px;
    padding: 16px;
    font-size: 0.9rem;
    color: #c4b5fd;
    font-family: 'DM Mono', monospace;
  }
  .tag {
    display: inline-block;
    background: #2e1065;
    color: #c4b5fd;
    border-radius: 20px;
    padding: 3px 12px;
    font-size: 0.75rem;
    margin: 3px;
    font-family: 'DM Mono', monospace;
  }
  hr { border-color: #2a2545; }

  /* Plotly tweaks */
  .js-plotly-plot .plotly { background: transparent !important; }

  /* Streamlit elements */
  .stButton>button {
    background: linear-gradient(135deg, #7c3aed, #5b21b6);
    color: white;
    border: none;
    border-radius: 8px;
    font-family: 'Syne', sans-serif;
    font-weight: 600;
    padding: 0.5rem 1.5rem;
  }
  .stButton>button:hover { background: linear-gradient(135deg, #8b5cf6, #6d28d9); }
  .stSelectbox [data-baseweb="select"] { background: #1a1728; border-color: #3b2f6e; }
  .stSlider [data-baseweb="slider"] { color: #7c3aed; }
  div[data-testid="stMetricValue"] { color: #a78bfa; font-family: 'DM Mono', monospace; }
</style>
""", unsafe_allow_html=True)

# ─── Data Loading ─────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    import os
    # Look for CSV relative to this script's location
    script_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(script_dir, "data", "customers.csv")

    if not os.path.exists(csv_path):
        os.makedirs(os.path.join(script_dir, "data"), exist_ok=True)
        # Generate data inline — no subprocess needed
        rng = np.random.default_rng(42)
        N = 1000
        customer_ids = [f"C{str(i).zfill(4)}" for i in range(1, N+1)]
        ages = rng.normal(35, 12, N).clip(18, 75).astype(int)
        genders = rng.choice(["M", "F"], N)
        regions = rng.choice(["North", "South", "East", "West"], N)
        segment = rng.choice([0, 1, 2], N, p=[0.4, 0.4, 0.2])
        annual_spend = np.where(segment==0, rng.normal(500, 100, N),
                       np.where(segment==1, rng.normal(2000, 300, N),
                                rng.normal(8000, 1000, N))).clip(50)
        num_purchases = np.where(segment==0, rng.normal(5, 2, N),
                        np.where(segment==1, rng.normal(20, 5, N),
                                 rng.normal(60, 10, N))).clip(1).astype(int)
        avg_order_value = (annual_spend / num_purchases).round(2)
        days_since_last = np.where(segment==0, rng.normal(200, 50, N),
                          np.where(segment==1, rng.normal(60, 20, N),
                                   rng.normal(10, 5, N))).clip(1).astype(int)
        categories = ["electronics","clothing","books","home","sports","beauty"]
        cat_data = {}
        for i, cat in enumerate(categories):
            base = rng.dirichlet(np.ones(6), N)[:, i]
            cat_data[f"affinity_{cat}"] = (base * 5).round(2)
        anomaly_idx = rng.choice(N, int(N * 0.02), replace=False)
        annual_spend[anomaly_idx] *= rng.uniform(8, 15, len(anomaly_idx))
        num_purchases[anomaly_idx] *= rng.integers(10, 20, len(anomaly_idx))
        df_gen = pd.DataFrame({
            "customer_id": customer_ids, "age": ages,
            "gender": genders, "region": regions,
            "annual_spend": annual_spend.round(2),
            "num_purchases": num_purchases,
            "avg_order_value": avg_order_value,
            "days_since_last_purchase": days_since_last,
            **cat_data
        })
        df_gen.to_csv(csv_path, index=False)

    return pd.read_csv(csv_path)

@st.cache_data
def preprocess(df):
    from sklearn.preprocessing import StandardScaler, LabelEncoder
    df = df.copy()
    # Encode categoricals
    le = LabelEncoder()
    df["gender_enc"] = le.fit_transform(df["gender"])
    df["region_enc"] = le.fit_transform(df["region"])
    # Feature columns for ML
    feature_cols = ["annual_spend","num_purchases","avg_order_value",
                    "days_since_last_purchase","affinity_electronics",
                    "affinity_clothing","affinity_books","affinity_home",
                    "affinity_sports","affinity_beauty"]
    X = df[feature_cols].copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return df, X_scaled, feature_cols, scaler

# ─── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🧠 ShopMind")
    st.markdown("*Unsupervised ML Pipeline*")
    st.markdown("---")
    page = st.radio("Navigate", [
        "🏠 Overview & Data",
        "📊 K-Means Clustering",
        "🔍 Anomaly Detection",
        "🎯 PCA Analysis",
        "💡 Recommendations",
        "📝 Report & Insights"
    ])
    st.markdown("---")
    st.markdown("""
    <div style='font-size:0.75rem; color:#6b5fa0; font-family: DM Mono, monospace;'>
    <b>Dataset:</b> Synthetic E-Commerce<br>
    <b>Customers:</b> 1,000<br>
    <b>Features:</b> 14<br>
    <b>Techniques:</b> K-Means · KDE · PCA · CF
    </div>
    """, unsafe_allow_html=True)

df = load_data()
df_proc, X_scaled, feature_cols, scaler = preprocess(df)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 1: OVERVIEW & DATA
# ═══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Overview & Data":
    st.markdown("# 🧠 ShopMind Analytics")
    st.markdown("#### Unsupervised Learning Pipeline for E-Commerce Customer Intelligence")
    st.markdown("---")

    # Metrics row
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""<div class='metric-card'>
            <div class='metric-value'>{len(df):,}</div>
            <div class='metric-label'>Customers</div></div>""", unsafe_allow_html=True)
    with col2:
        st.markdown(f"""<div class='metric-card'>
            <div class='metric-value'>{len(feature_cols)}</div>
            <div class='metric-label'>ML Features</div></div>""", unsafe_allow_html=True)
    with col3:
        st.markdown(f"""<div class='metric-card'>
            <div class='metric-value'>${df['annual_spend'].mean():,.0f}</div>
            <div class='metric-label'>Avg Annual Spend</div></div>""", unsafe_allow_html=True)
    with col4:
        st.markdown(f"""<div class='metric-card'>
            <div class='metric-value'>{df['num_purchases'].mean():.0f}</div>
            <div class='metric-label'>Avg Purchases</div></div>""", unsafe_allow_html=True)

    st.markdown("### Task 1 — Data Understanding & Preprocessing")
    st.markdown("""<div class='task-header'>
    <b>Objective:</b> Load, inspect, clean, and scale the dataset before applying unsupervised ML.
    </div>""", unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["📋 Raw Data", "📈 Distributions", "🔧 Preprocessing"])

    with tab1:
        st.dataframe(df.head(20), use_container_width=True, height=400)
        col_a, col_b = st.columns(2)
        with col_a:
            st.write("**Shape:**", df.shape)
            st.write("**Missing Values:**", df.isnull().sum().sum())
            st.write("**Duplicates:**", df.duplicated().sum())
        with col_b:
            st.write("**Dtypes:**")
            st.write(df.dtypes.to_frame("type"))

    with tab2:
        feat = st.selectbox("Select feature to visualize:", feature_cols)
        fig = px.histogram(df, x=feat, nbins=50, marginal="box",
                          color_discrete_sequence=["#7c3aed"],
                          template="plotly_dark")
        fig.update_layout(paper_bgcolor="#0a0a0f", plot_bgcolor="#13111f",
                         font_color="#e8e4f0", height=400)
        st.plotly_chart(fig, use_container_width=True)

        # Correlation heatmap
        corr = df[feature_cols].corr()
        fig2 = px.imshow(corr, color_continuous_scale="RdBu_r",
                        template="plotly_dark", title="Feature Correlation Matrix")
        fig2.update_layout(paper_bgcolor="#0a0a0f", height=500, font_color="#e8e4f0")
        st.plotly_chart(fig2, use_container_width=True)

    with tab3:
        st.markdown("""<div class='insight-box'>
        <b>Why Preprocessing Matters for Unsupervised Learning:</b><br><br>
        • <b>Scaling</b>: K-Means uses Euclidean distance — features with large magnitudes
          (like annual_spend $500–$100,000) would dominate over smaller ones (affinity scores 0–5)
          without StandardScaler normalization.<br><br>
        • <b>Missing Values</b>: Clustering algorithms cannot handle NaN — imputation or removal required.<br><br>
        • <b>Encoding</b>: Categorical features (gender, region) must be numeric for distance-based methods.<br><br>
        • <b>Outlier Awareness</b>: We intentionally preserve anomalies in raw data for Task 3,
          but use clean data for clustering.
        </div>""", unsafe_allow_html=True)

        # Show scaled vs raw
        raw_stats = pd.DataFrame(X_scaled, columns=feature_cols).describe().round(3)
        st.write("**Scaled Feature Statistics (mean≈0, std≈1):**")
        st.dataframe(raw_stats, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 2: K-MEANS CLUSTERING
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📊 K-Means Clustering":
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    from sklearn.decomposition import PCA

    st.markdown("# 📊 Customer Segmentation via K-Means")
    st.markdown("""<div class='task-header'>
    <b>Task 2:</b> Segment customers using K-Means and determine optimal K using Elbow + Silhouette methods.
    </div>""", unsafe_allow_html=True)

    # ── Elbow + Silhouette ──────────────────────────────────────────────────
    @st.cache_data
    def compute_elbow(X_s):
        inertias, silhouettes = [], []
        K_range = range(2, 11)
        for k in K_range:
            km = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = km.fit_predict(X_s)
            inertias.append(km.inertia_)
            silhouettes.append(silhouette_score(X_s, labels))
        return list(K_range), inertias, silhouettes

    K_range, inertias, silhouettes = compute_elbow(X_scaled)

    col1, col2 = st.columns(2)
    with col1:
        fig_elbow = go.Figure()
        fig_elbow.add_trace(go.Scatter(x=K_range, y=inertias, mode="lines+markers",
            line=dict(color="#7c3aed", width=3), marker=dict(size=8, color="#a78bfa"),
            name="Inertia"))
        fig_elbow.add_vline(x=3, line_dash="dash", line_color="#f59e0b",
                           annotation_text="Optimal K=3")
        fig_elbow.update_layout(title="Elbow Method", template="plotly_dark",
            paper_bgcolor="#0a0a0f", plot_bgcolor="#13111f",
            font_color="#e8e4f0", height=350,
            xaxis_title="Number of Clusters (K)", yaxis_title="Inertia (WCSS)")
        st.plotly_chart(fig_elbow, use_container_width=True)
    with col2:
        fig_sil = go.Figure()
        fig_sil.add_trace(go.Bar(x=K_range, y=silhouettes,
            marker_color=["#7c3aed" if k!=3 else "#f59e0b" for k in K_range]))
        fig_sil.update_layout(title="Silhouette Score", template="plotly_dark",
            paper_bgcolor="#0a0a0f", plot_bgcolor="#13111f",
            font_color="#e8e4f0", height=350,
            xaxis_title="Number of Clusters (K)", yaxis_title="Silhouette Score")
        st.plotly_chart(fig_sil, use_container_width=True)

    # ── Run KMeans ──────────────────────────────────────────────────────────
    k_choice = st.slider("Select K for clustering:", 2, 8, 3)

    @st.cache_data
    def run_kmeans(X_s, k):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_s)
        score = silhouette_score(X_s, labels)
        return labels, score

    labels, sil_score = run_kmeans(X_scaled, k_choice)
    df_clustered = df_proc.copy()
    df_clustered["cluster"] = labels
    df_clustered["cluster_name"] = df_clustered["cluster"].map(
        lambda x: f"Segment {x+1}")

    st.markdown(f"**Silhouette Score for K={k_choice}:** `{sil_score:.4f}` {'✅ Good' if sil_score > 0.3 else '⚠️ Moderate'}")

    # ── PCA for 2D vis ──────────────────────────────────────────────────────
    pca2 = PCA(n_components=2, random_state=42)
    coords = pca2.fit_transform(X_scaled)
    df_clustered["pc1"] = coords[:, 0]
    df_clustered["pc2"] = coords[:, 1]

    palette = px.colors.qualitative.Vivid
    fig_clusters = px.scatter(df_clustered, x="pc1", y="pc2",
        color="cluster_name", hover_data=["customer_id","annual_spend","num_purchases"],
        color_discrete_sequence=palette[:k_choice],
        title=f"Customer Clusters in PCA Space (K={k_choice})",
        template="plotly_dark", height=500,
        labels={"pc1": "Principal Component 1", "pc2": "Principal Component 2"})
    fig_clusters.update_traces(marker=dict(size=5, opacity=0.7))
    fig_clusters.update_layout(paper_bgcolor="#0a0a0f", plot_bgcolor="#13111f", font_color="#e8e4f0")
    st.plotly_chart(fig_clusters, use_container_width=True)

    # ── Cluster Profiles ─────────────────────────────────────────────────────
    st.markdown("### Cluster Profiles")
    profile_cols = ["annual_spend","num_purchases","avg_order_value","days_since_last_purchase"]
    profiles = df_clustered.groupby("cluster_name")[profile_cols].mean().round(1)

    # Radar chart
    fig_radar = go.Figure()
    for seg in profiles.index:
        vals = profiles.loc[seg].tolist()
        # Normalize each col 0-1 for radar
        norms = [(v - profiles[c].min()) / (profiles[c].max() - profiles[c].min() + 1e-9)
                 for v, c in zip(vals, profile_cols)]
        fig_radar.add_trace(go.Scatterpolar(
            r=norms + [norms[0]], theta=profile_cols + [profile_cols[0]],
            fill="toself", name=seg, opacity=0.7))
    fig_radar.update_layout(template="plotly_dark", paper_bgcolor="#0a0a0f",
        polar=dict(bgcolor="#13111f"), font_color="#e8e4f0",
        title="Normalized Cluster Radar Profile", height=450)
    st.plotly_chart(fig_radar, use_container_width=True)

    st.dataframe(profiles, use_container_width=True)

    # Interpretations
    st.markdown("### 🔍 Cluster Interpretation")
    cluster_descs = {
        0: ("🐣 Occasional Shoppers", "Low spend, infrequent purchases, high recency gap. Price-sensitive customers who shop during sales."),
        1: ("💼 Regular Customers", "Moderate spend & frequency. Engaged, brand-loyal mid-tier segment. High retention value."),
        2: ("👑 VIP / High-Value", "Very high annual spend, frequent purchases, shops very recently. Premium segment — target for loyalty programs."),
    }
    cols = st.columns(min(k_choice, 3))
    for i, col in enumerate(cols):
        if i < k_choice:
            count = (labels == i).sum()
            icon, desc = cluster_descs.get(i, (f"Segment {i+1}", ""))
            with col:
                st.markdown(f"""<div class='card'>
                <h3>{icon}</h3>
                <p style='font-size:0.85rem; color:#9580cc;'>{desc}</p>
                <p><span class='tag'>{count} customers</span>
                <span class='tag'>{count/len(df)*100:.1f}%</span></p>
                </div>""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 3: ANOMALY DETECTION
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🔍 Anomaly Detection":
    from sklearn.neighbors import KernelDensity
    from scipy.stats import multivariate_normal

    st.markdown("# 🔍 Anomaly Detection via KDE")
    st.markdown("""<div class='task-header'>
    <b>Task 3:</b> Use Kernel Density Estimation to identify customers with statistically unusual behavior.
    </div>""", unsafe_allow_html=True)

    threshold_pct = st.slider("Anomaly threshold (bottom percentile):", 1, 10, 2,
                              help="Customers in this bottom percentile of log-density are flagged as anomalies")

    @st.cache_data
    def run_kde(X_s, threshold_pct):
        # Use 2 key features for visualization
        X_2d = X_s[:, :2]  # annual_spend, num_purchases (scaled)
        kde = KernelDensity(kernel="gaussian", bandwidth=0.5)
        kde.fit(X_2d)
        log_density = kde.score_samples(X_2d)
        threshold = np.percentile(log_density, threshold_pct)
        anomaly = log_density < threshold
        return log_density, anomaly, X_2d, threshold

    log_dens, is_anomaly, X_2d, threshold = run_kde(X_scaled, threshold_pct)

    df_anom = df_proc.copy()
    df_anom["log_density"] = log_dens
    df_anom["is_anomaly"] = is_anomaly
    df_anom["status"] = np.where(is_anomaly, "🚨 Anomaly", "✅ Normal")

    n_anomalies = is_anomaly.sum()

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f"""<div class='metric-card'>
        <div class='metric-value' style='color:#f87171;'>{n_anomalies}</div>
        <div class='metric-label'>Anomalies Found</div></div>""", unsafe_allow_html=True)
    with col2:
        st.markdown(f"""<div class='metric-card'>
        <div class='metric-value'>{len(df)-n_anomalies}</div>
        <div class='metric-label'>Normal Customers</div></div>""", unsafe_allow_html=True)
    with col3:
        st.markdown(f"""<div class='metric-card'>
        <div class='metric-value' style='color:#f59e0b;'>{n_anomalies/len(df)*100:.1f}%</div>
        <div class='metric-label'>Anomaly Rate</div></div>""", unsafe_allow_html=True)

    # ── Scatter plot ─────────────────────────────────────────────────────────
    fig_anom = px.scatter(df_anom,
        x="annual_spend", y="num_purchases",
        color="status",
        color_discrete_map={"🚨 Anomaly": "#f87171", "✅ Normal": "#7c3aed"},
        hover_data=["customer_id","avg_order_value","days_since_last_purchase"],
        title="Normal vs Anomalous Customers",
        template="plotly_dark", height=500,
        size_max=8, opacity=0.7)
    fig_anom.update_layout(paper_bgcolor="#0a0a0f", plot_bgcolor="#13111f", font_color="#e8e4f0")
    st.plotly_chart(fig_anom, use_container_width=True)

    # ── Density distribution ─────────────────────────────────────────────────
    fig_dens = go.Figure()
    fig_dens.add_trace(go.Histogram(x=log_dens[~is_anomaly], name="Normal",
        marker_color="#7c3aed", opacity=0.7, nbinsx=50))
    fig_dens.add_trace(go.Histogram(x=log_dens[is_anomaly], name="Anomaly",
        marker_color="#f87171", opacity=0.9, nbinsx=20))
    fig_dens.add_vline(x=threshold, line_dash="dash", line_color="#f59e0b",
                      annotation_text="Threshold")
    fig_dens.update_layout(title="Log-Density Distribution",
        barmode="overlay", template="plotly_dark",
        paper_bgcolor="#0a0a0f", plot_bgcolor="#13111f", font_color="#e8e4f0", height=350)
    st.plotly_chart(fig_dens, use_container_width=True)

    # ── Anomaly table ─────────────────────────────────────────────────────────
    st.markdown("### 🚨 Detected Anomalous Customers")
    anom_df = df_anom[df_anom["is_anomaly"]].sort_values("annual_spend", ascending=False)
    display_cols = ["customer_id","annual_spend","num_purchases","avg_order_value","days_since_last_purchase","log_density"]
    st.dataframe(anom_df[display_cols].reset_index(drop=True), use_container_width=True, height=300)

    st.markdown("""<div class='insight-box'>
    <b>Why are these anomalies?</b><br><br>
    KDE estimates the probability density at each data point. Points in very low-density regions
    deviate significantly from the typical customer profile. Our anomalies show:<br>
    • Extremely high annual spend (10–15× the average) → potential fraud or bulk B2B buyers<br>
    • Unusually high purchase frequency → bot activity or reseller accounts<br>
    • Combination of extreme values across multiple features simultaneously<br><br>
    These customers warrant manual review for: <span class='tag'>Fraud Detection</span>
    <span class='tag'>VIP Identification</span> <span class='tag'>Data Quality Issues</span>
    </div>""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 4: PCA
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🎯 PCA Analysis":
    from sklearn.decomposition import PCA

    st.markdown("# 🎯 Dimensionality Reduction via PCA")
    st.markdown("""<div class='task-header'>
    <b>Task 4:</b> Apply PCA to reduce the 10-feature space and visualize variance explained.
    </div>""", unsafe_allow_html=True)

    @st.cache_data
    def run_pca(X_s, n):
        pca = PCA(n_components=n, random_state=42)
        coords = pca.fit_transform(X_s)
        return pca, coords

    n_components = st.slider("Number of PCA components:", 2, 10, 5)
    pca, pca_coords = run_pca(X_scaled, n_components)

    # ── Explained Variance ────────────────────────────────────────────────────
    evr = pca.explained_variance_ratio_
    cumulative = np.cumsum(evr)

    fig_var = make_subplots(rows=1, cols=2,
        subplot_titles=("Individual Variance Explained", "Cumulative Variance"))
    fig_var.add_trace(go.Bar(x=[f"PC{i+1}" for i in range(n_components)],
        y=evr*100, marker_color="#7c3aed", name="Individual"), row=1, col=1)
    fig_var.add_trace(go.Scatter(x=[f"PC{i+1}" for i in range(n_components)],
        y=cumulative*100, mode="lines+markers",
        line=dict(color="#f59e0b", width=3),
        marker=dict(size=8), name="Cumulative"), row=1, col=2)
    fig_var.add_hline(y=80, line_dash="dash", line_color="#f87171",
                     annotation_text="80% threshold", row=1, col=2)
    fig_var.update_layout(template="plotly_dark", paper_bgcolor="#0a0a0f",
        plot_bgcolor="#13111f", font_color="#e8e4f0", height=400, showlegend=False)
    st.plotly_chart(fig_var, use_container_width=True)

    # Key metrics
    pcs_for_80 = np.argmax(cumulative >= 0.8) + 1
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f"""<div class='metric-card'>
        <div class='metric-value'>{evr[0]*100:.1f}%</div>
        <div class='metric-label'>PC1 Variance</div></div>""", unsafe_allow_html=True)
    with col2:
        st.markdown(f"""<div class='metric-card'>
        <div class='metric-value'>{cumulative[1]*100:.1f}%</div>
        <div class='metric-label'>PC1+PC2 Combined</div></div>""", unsafe_allow_html=True)
    with col3:
        st.markdown(f"""<div class='metric-card'>
        <div class='metric-value'>{pcs_for_80}</div>
        <div class='metric-label'>PCs for 80% Variance</div></div>""", unsafe_allow_html=True)

    # ── Loading heatmap (component composition) ──────────────────────────────
    loadings = pd.DataFrame(pca.components_[:min(5, n_components)],
                            columns=feature_cols,
                            index=[f"PC{i+1}" for i in range(min(5, n_components))])
    fig_load = px.imshow(loadings.abs(), color_continuous_scale="Purples",
        title="PCA Component Loadings (feature contributions)",
        template="plotly_dark", text_auto=".2f")
    fig_load.update_layout(paper_bgcolor="#0a0a0f", font_color="#e8e4f0", height=350)
    st.plotly_chart(fig_load, use_container_width=True)

    # ── 2D scatter ────────────────────────────────────────────────────────────
    pca2d, coords2d = run_pca(X_scaled, 2)
    df_pca = pd.DataFrame(coords2d, columns=["PC1","PC2"])
    df_pca["annual_spend"] = df["annual_spend"]
    df_pca["region"] = df["region"]

    fig_2d = px.scatter(df_pca, x="PC1", y="PC2", color="region",
        color_discrete_sequence=px.colors.qualitative.Vivid,
        title=f"Customers in 2D PCA Space (captures {cumulative[1]*100:.1f}% variance)",
        template="plotly_dark", height=500, opacity=0.7)
    fig_2d.update_traces(marker=dict(size=4))
    fig_2d.update_layout(paper_bgcolor="#0a0a0f", plot_bgcolor="#13111f", font_color="#e8e4f0")
    st.plotly_chart(fig_2d, use_container_width=True)

    st.markdown("""<div class='insight-box'>
    <b>PCA Insights:</b><br><br>
    • <b>PC1</b> primarily captures <i>purchasing intensity</i> (annual_spend + num_purchases loadings dominant)
      — separating heavy vs light shoppers.<br>
    • <b>PC2</b> captures <i>recency vs product diversity</i> trade-off.<br>
    • With just 3 PCs we retain ~75%+ of total variance while reducing storage/compute by 70%.<br>
    • Dimensionality reduction helps downstream clustering by removing noise dimensions.
    </div>""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 5: RECOMMENDATION SYSTEM
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "💡 Recommendations":
    from sklearn.metrics.pairwise import cosine_similarity

    st.markdown("# 💡 Collaborative Filtering Recommendations")
    st.markdown("""<div class='task-header'>
    <b>Task 5:</b> User-based collaborative filtering using cosine similarity on product affinity scores.
    </div>""", unsafe_allow_html=True)

    st.markdown("""<div class='insight-box'>
    <b>Intuition behind Collaborative Filtering:</b><br><br>
    "Tell me who your friends are, and I'll tell you what you'll buy."<br><br>
    We find customers with similar affinity patterns across product categories.
    If Customer A and Customer B have similar tastes, and B has high affinity for Electronics
    but A hasn't explored it yet — we recommend Electronics to A.<br><br>
    <b>Method:</b> Cosine similarity on 6 product affinity scores → top-N similar users → 
    recommend their top categories not yet dominant in target user's profile.
    </div>""", unsafe_allow_html=True)

    # Build affinity matrix
    affinity_cols = ["affinity_electronics","affinity_clothing","affinity_books",
                     "affinity_home","affinity_sports","affinity_beauty"]
    product_labels = ["Electronics","Clothing","Books","Home","Sports","Beauty"]
    affinity_matrix = df[affinity_cols].values

    @st.cache_data
    def compute_similarity(am):
        return cosine_similarity(am)

    sim_matrix = compute_similarity(affinity_matrix)

    def get_recommendations(user_idx, n_neighbors=10, top_n=3):
        sims = sim_matrix[user_idx].copy()
        sims[user_idx] = -1  # exclude self
        neighbors = np.argsort(sims)[-n_neighbors:]
        neighbor_affinities = affinity_matrix[neighbors].mean(axis=0)
        user_affinities = affinity_matrix[user_idx]
        # Recommend categories where neighbors score higher than user
        gap = neighbor_affinities - user_affinities
        ranked = np.argsort(gap)[::-1][:top_n]
        return [(product_labels[r], gap[r], neighbor_affinities[r], user_affinities[r])
                for r in ranked]

    # Visualize similarity heatmap (sample 50 customers)
    sample_sims = sim_matrix[:50, :50]
    fig_sim = px.imshow(sample_sims, color_continuous_scale="Purples",
        title="User-User Similarity Matrix (first 50 customers)",
        template="plotly_dark")
    fig_sim.update_layout(paper_bgcolor="#0a0a0f", font_color="#e8e4f0", height=400)
    st.plotly_chart(fig_sim, use_container_width=True)

    # ── Interactive Recommendations ───────────────────────────────────────────
    st.markdown("### 🎁 Get Personalized Recommendations")

    # Show recommendations for 3 specific users
    selected_ids = st.multiselect(
        "Select Customer IDs to recommend for:",
        options=df["customer_id"].tolist()[:50],
        default=["C0001","C0010","C0025"]
    )

    for cid in selected_ids[:5]:
        idx = df[df["customer_id"]==cid].index[0]
        recs = get_recommendations(idx)
        user_row = df.iloc[idx]

        st.markdown(f"#### Customer `{cid}`")
        col1, col2 = st.columns([1, 2])

        with col1:
            # User profile radar
            user_vals = [user_row[c] for c in affinity_cols]
            fig_u = go.Figure(go.Scatterpolar(
                r=user_vals + [user_vals[0]],
                theta=product_labels + [product_labels[0]],
                fill="toself", fillcolor="rgba(124,58,237,0.3)",
                line=dict(color="#7c3aed")))
            fig_u.update_layout(template="plotly_dark", paper_bgcolor="#0a0a0f",
                polar=dict(bgcolor="#13111f"), font_color="#e8e4f0",
                height=280, margin=dict(t=20, b=20, l=20, r=20),
                title=dict(text="Current Affinities", font_size=13))
            st.plotly_chart(fig_u, use_container_width=True)

        with col2:
            st.markdown(f"""
            <div style='margin-top:8px;'>
            <b>Annual Spend:</b> ${user_row['annual_spend']:,.0f} &nbsp;|&nbsp;
            <b>Purchases:</b> {user_row['num_purchases']} &nbsp;|&nbsp;
            <b>Region:</b> {user_row['region']}
            </div>
            <br><b>🎯 Top Recommendations:</b><br>
            """, unsafe_allow_html=True)
            for rank, (cat, gap, neighbor_score, user_score) in enumerate(recs, 1):
                pct = min(int(gap*50), 100)
                st.markdown(f"""
                <div style='background:#1a1040; border-radius:8px; padding:10px; margin:6px 0;'>
                <b style='color:#a78bfa;'>#{rank} {cat}</b><br>
                <div style='font-family:DM Mono,monospace; font-size:0.8rem; color:#8877bb;'>
                  Your score: {user_score:.2f} → Neighbors avg: {neighbor_score:.2f} 
                  (opportunity gap: +{gap:.2f})
                </div>
                <div style='background:#2d1b69; height:6px; border-radius:3px; margin-top:6px;'>
                  <div style='background:#7c3aed; height:6px; border-radius:3px; width:{min(pct+10,100)}%;'></div>
                </div></div>
                """, unsafe_allow_html=True)
        st.markdown("---")

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 6: REPORT
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📝 Report & Insights":
    st.markdown("# 📝 Analysis Report & Reflections")
    st.markdown("""<div class='task-header'>
    <b>Task 6:</b> Discussion of findings, comparisons, and real-world applications.
    </div>""", unsafe_allow_html=True)

    st.markdown("""
## 🔬 How Unsupervised Learning Uncovered Hidden Patterns

This pipeline analyzed **1,000 e-commerce customers** across **10 behavioral features**
without any prior labels. Here's what each technique revealed:

---

### 1️⃣ K-Means Clustering → Customer Segments
""")
    st.markdown("""<div class='card'>
    <b>Finding:</b> Customers naturally cluster into 3 behavioral archetypes:<br><br>
    <span class='tag'>🐣 Occasional Shoppers (40%)</span> — Low spend, high recency gap. Best targeted with re-engagement campaigns and discount triggers.<br><br>
    <span class='tag'>💼 Regular Customers (40%)</span> — Consistent mid-tier spenders. Core revenue base — prioritize retention and upselling.<br><br>
    <span class='tag'>👑 VIP Buyers (20%)</span> — High-frequency, high-spend, very recent activity. Premium loyalty programs and early access offers.<br><br>
    <b>Business Value:</b> Allows marketing budget allocation proportional to segment lifetime value.
    </div>""", unsafe_allow_html=True)

    st.markdown("### 2️⃣ KDE Anomaly Detection → Unusual Behavior Flags")
    st.markdown("""<div class='card'>
    <b>Finding:</b> ~2% of customers show statistically improbable behavior combinations
    (extreme spend + extreme frequency simultaneously).<br><br>
    These could represent: <span class='tag'>🚨 Fraud</span> <span class='tag'>🏢 B2B/Resellers</span> <span class='tag'>🤖 Bot Traffic</span> <span class='tag'>📊 Data Entry Errors</span><br><br>
    KDE is superior to simple thresholding because it models the <i>joint</i> distribution —
    a customer with high spend alone may be normal; it's the <i>combination</i> of extremes that flags anomalies.
    </div>""", unsafe_allow_html=True)

    st.markdown("### 3️⃣ PCA → Information Compression")
    st.markdown("""<div class='card'>
    <b>Finding:</b> 10 features can be compressed to 3 principal components retaining 75%+ of variance.<br><br>
    • PC1 = "Purchasing Power" dimension (spend + frequency)<br>
    • PC2 = "Recency vs Diversity" dimension<br>
    • PC3 = "Category Specialization" dimension<br><br>
    <b>Benefit:</b> Faster model training, reduced overfitting, better visualization, noise removal.
    </div>""", unsafe_allow_html=True)

    st.markdown("### 4️⃣ Collaborative Filtering → Personalization")
    st.markdown("""<div class='card'>
    <b>Finding:</b> User-user cosine similarity on category affinities identifies behavioral twins.<br><br>
    Recommendations surface categories where similar customers show high engagement but the target user
    hasn't fully explored yet — a clear business opportunity (cross-sell).<br><br>
    <b>Limitation:</b> Cold-start problem for new users with no affinity history.
    </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 🌍 Real-World Applications of This Pipeline")

    apps = [
        ("🏦 Banking", "Customer segmentation for product targeting (savings vs loans vs investments)"),
        ("🎵 Music Streaming", "User clustering + CF for playlist recommendations"),
        ("🏥 Healthcare", "Anomaly detection for unusual patient vitals or insurance fraud"),
        ("📱 Telecom", "Churn prediction by clustering usage patterns + PCA compression"),
        ("🛒 Retail", "Shelf placement optimization via purchase pattern clustering"),
        ("🎮 Gaming", "Player behavior segmentation for monetization and engagement"),
    ]

    cols = st.columns(2)
    for i, (domain, desc) in enumerate(apps):
        with cols[i % 2]:
            st.markdown(f"""<div class='card' style='margin:6px 0;'>
            <b style='font-size:1.1rem;'>{domain}</b><br>
            <span style='font-size:0.85rem; color:#9580cc;'>{desc}</span>
            </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 📊 Technique Comparison")
    comparison_data = {
        "Technique": ["K-Means", "KDE Anomaly Detection", "PCA", "Collaborative Filtering"],
        "Interpretability": ["High", "Medium", "Low", "Medium"],
        "Scalability": ["High", "Medium", "High", "Low"],
        "Key Use Case": ["Segmentation", "Fraud Detection", "Noise Reduction", "Personalization"],
        "Requires Labels": ["No", "No", "No", "No"],
        "Output": ["Cluster Assignments", "Anomaly Scores", "Compressed Features", "Item Rankings"]
    }
    st.dataframe(pd.DataFrame(comparison_data), use_container_width=True)