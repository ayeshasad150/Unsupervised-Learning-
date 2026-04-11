import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

np.random.seed(42)
N = 1000

# Customer demographics
customer_ids = [f"C{str(i).zfill(4)}" for i in range(1, N+1)]
ages = np.random.normal(35, 12, N).clip(18, 75).astype(int)
genders = np.random.choice(["M", "F"], N)
regions = np.random.choice(["North", "South", "East", "West"], N)

# Spending behavior (3 natural segments)
segment = np.random.choice([0, 1, 2], N, p=[0.4, 0.4, 0.2])
annual_spend    = np.where(segment==0, np.random.normal(500, 100, N),
                  np.where(segment==1, np.random.normal(2000, 300, N),
                           np.random.normal(8000, 1000, N))).clip(50)
num_purchases   = np.where(segment==0, np.random.normal(5, 2, N),
                  np.where(segment==1, np.random.normal(20, 5, N),
                           np.random.normal(60, 10, N))).clip(1).astype(int)
avg_order_value = (annual_spend / num_purchases).round(2)
days_since_last = np.where(segment==0, np.random.normal(200, 50, N),
                  np.where(segment==1, np.random.normal(60, 20, N),
                           np.random.normal(10, 5, N))).clip(1).astype(int)

# Product category preferences (0–1 affinity scores)
categories = ["Electronics", "Clothing", "Books", "Home", "Sports", "Beauty"]
cat_data = {}
for i, cat in enumerate(categories):
    base = np.random.dirichlet(np.ones(6), N)[:, i]
    cat_data[f"affinity_{cat.lower()}"] = (base * 5).round(2)

# Inject anomalies (~2% of data)
anomaly_idx = np.random.choice(N, int(N * 0.02), replace=False)
annual_spend[anomaly_idx] *= np.random.uniform(8, 15, len(anomaly_idx))
num_purchases[anomaly_idx] *= np.random.randint(10, 20, len(anomaly_idx))

df = pd.DataFrame({
    "customer_id": customer_ids,
    "age": ages,
    "gender": genders,
    "region": regions,
    "annual_spend": annual_spend.round(2),
    "num_purchases": num_purchases,
    "avg_order_value": avg_order_value,
    "days_since_last_purchase": days_since_last,
    **cat_data
})

df.to_csv("/home/claude/ecommerce_ml/data/customers.csv", index=False)
print(f"Dataset created: {df.shape}")
print(df.describe())