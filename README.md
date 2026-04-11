# 🧠 ShopMind Analytics — Unsupervised ML Pipeline

> A complete unsupervised machine learning pipeline for e-commerce customer intelligence, built with Streamlit.

![Python](https://img.shields.io/badge/Python-3.9+-blue) 
![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-red)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange)

---

## 📋 Assignment Overview

**Objective:** Apply unsupervised learning to analyze customer behavior, detect anomalies, reduce dimensionality, and build a recommendation system.

**Dataset:** Synthetic e-commerce dataset (1,000 customers, 14 features) — auto-generated on first run.

---

## 🚀 Quick Start

```bash
# Clone repo
git clone https://github.com/yourusername/shopmind-analytics.git
cd shopmind-analytics

# Install dependencies
pip install -r requirements.txt

# Run the Streamlit app
streamlit run app.py
```

---

## 📁 Project Structure

```
ecommerce_ml/
│
├── app.py                  # Main Streamlit application (all 6 tasks)
├── requirements.txt        # Python dependencies
├── README.md               # This file
│
└── data/
    ├── generate_data.py    # Synthetic dataset generator
    └── customers.csv       # Auto-generated on first run
```

---

## 🔬 Techniques Implemented

### Task 1 — Data Understanding & Preprocessing
- Dataset inspection, missing value checks, duplicate detection
- StandardScaler normalization, LabelEncoder for categoricals
- Feature correlation heatmap and distribution analysis

### Task 2 — K-Means Clustering
- **Method:** K-Means with configurable K
- **Optimal K Selection:** Elbow Method (WCSS) + Silhouette Score
- **Result:** 3 natural customer segments (Occasional / Regular / VIP)
- **Visualization:** PCA 2D scatter + radar profile charts

### Task 3 — Anomaly Detection (KDE)
- **Method:** Kernel Density Estimation (Gaussian kernel, bandwidth=0.5)
- **Logic:** Customers in the bottom N-th percentile of log-density flagged as anomalies
- **Result:** ~2% anomaly rate — likely fraud, bots, or B2B resellers
- **Visualization:** Normal vs anomaly scatter + density distribution

### Task 4 — PCA Dimensionality Reduction
- **Method:** sklearn PCA on 10-feature standardized space
- **Result:** 3 PCs capture ~75% variance (reducing 10D → 3D)
- **Visualization:** Scree plot, cumulative variance, loading heatmap, 2D scatter

### Task 5 — Collaborative Filtering Recommendation System
- **Method:** User-based CF using cosine similarity on affinity scores
- **Logic:** Find top-N similar users → recommend their high-scoring categories
- **Output:** Top-3 category recommendations per customer with opportunity gap score

### Task 6 — Analysis & Reflection
- Technique comparison table
- Real-world application domains
- Key insights from each method

---

## 📊 Dataset Features

| Feature | Type | Description |
|---------|------|-------------|
| customer_id | String | Unique customer identifier |
| age | Integer | Customer age (18–75) |
| gender | Categorical | M / F |
| region | Categorical | North / South / East / West |
| annual_spend | Float | Total annual spending ($) |
| num_purchases | Integer | Number of purchases per year |
| avg_order_value | Float | Average order value ($) |
| days_since_last_purchase | Integer | Recency metric |
| affinity_electronics | Float | Product category affinity (0–5) |
| affinity_clothing | Float | Product category affinity (0–5) |
| affinity_books | Float | Product category affinity (0–5) |
| affinity_home | Float | Product category affinity (0–5) |
| affinity_sports | Float | Product category affinity (0–5) |
| affinity_beauty | Float | Product category affinity (0–5) |

---

## 🔑 Key Findings

1. **Clustering:** 3 clear customer archetypes exist — Occasional (40%), Regular (40%), VIP (20%)
2. **Anomaly Detection:** ~20 customers show statistically improbable behavior combinations
3. **PCA:** 10 features compress to 3 principal components retaining 75%+ variance
4. **Recommendations:** Cosine similarity effectively identifies behavioral twins for cross-selling

---

## 🛠 Technologies

- **Streamlit** — Interactive web UI
- **scikit-learn** — K-Means, PCA, KDE, preprocessing
- **Plotly** — Interactive visualizations
- **NumPy / Pandas** — Data manipulation
- **SciPy** — Statistical functions

---

## 👤 Author

**[Your Name]**  
ML Engineer | Data Scientist  
*Assignment: Unsupervised Learning Pipeline*