# =========================================================
# Customer Segmentation using K-Means Clustering
# =========================================================

# Import Required Libraries
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# =========================================================
# STEP 1: Create Sample Dataset
# =========================================================

data = {
    "customer_id": ["C001", "C002", "C003", "C004", "C005"],
    "tenure": [2, 36, 60, 5, 48],
    "monthly_charges": [700, 500, 900, 650, 800],
    "total_charges": [1400, 18000, 54000, 3250, 38400],
    "contract": [
        "month-to-month",
        "one-year",
        "two-year",
        "month-to-month",
        "two-year"
    ]
}

# Convert dictionary into DataFrame
df = pd.DataFrame(data)

print("\n================ ORIGINAL DATASET ================\n")
print(df)

# =========================================================
# STEP 2: Encode Contract Column using map()
# =========================================================

contract_mapping = {
    "month-to-month": 0,
    "one-year": 1,
    "two-year": 2
}

df["contract"] = df["contract"].map(contract_mapping)

print("\n================ ENCODED DATASET ================\n")
print(df)

# =========================================================
# STEP 3: Select Features
# =========================================================

features = [
    "tenure",
    "monthly_charges",
    "total_charges",
    "contract"
]

X = df[features]

# =========================================================
# STEP 4: Apply Standard Scaling
# =========================================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

print("\n================ SCALED FEATURES ================\n")
print(X_scaled)

# =========================================================
# STEP 5: Elbow Method
# =========================================================

print("\n================ ELBOW METHOD ================\n")

inertia_values = []

# Maximum clusters cannot exceed number of samples
for k in range(1, 6):

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    kmeans.fit(X_scaled)

    inertia_values.append(kmeans.inertia_)

    print(f"K = {k} --> Inertia = {kmeans.inertia_}")

# =========================================================
# STEP 6: Final K-Means Model with K = 3
# =========================================================

print("\n================ FINAL KMEANS MODEL ================\n")

final_kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

final_kmeans.fit(X_scaled)

# Extract Cluster Labels
cluster_labels = final_kmeans.labels_

# Add Cluster Labels to DataFrame
df["cluster"] = cluster_labels

print("\n================ DATA WITH CLUSTERS ================\n")
print(df)

# =========================================================
# STEP 7: Print Cluster Centers
# =========================================================

print("\n================ CLUSTER CENTERS ================\n")

print(final_kmeans.cluster_centers_)

# =========================================================
# STEP 8: Assign New Customer to a Cluster
# =========================================================

print("\n================ NEW CUSTOMER PREDICTION ================\n")

# New Customer Data
# tenure = 10
# monthly_charges = 720
# total_charges = 7200
# contract = month-to-month --> 0

# Create New Customer DataFrame
new_customer = pd.DataFrame({
    "tenure": [10],
    "monthly_charges": [720],
    "total_charges": [7200],
    "contract": [0]
})

# Scale New Customer using SAME scaler
new_customer_scaled = scaler.transform(new_customer)

# Predict Cluster
predicted_cluster = final_kmeans.predict(new_customer_scaled)

print(f"New Customer belongs to Cluster: {predicted_cluster[0]}")

# =========================================================
# END
# =========================================================