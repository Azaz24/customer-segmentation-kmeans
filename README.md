# Customer Segmentation using K-Means Clustering

## Project Overview

This project demonstrates customer segmentation using the K-Means clustering algorithm in Python.

A telecom company dataset containing customer tenure, monthly charges, total charges, and contract type is analyzed to group customers into meaningful clusters.

The project includes:
- Data preprocessing
- Encoding categorical variables
- Feature scaling
- Elbow method for selecting K
- K-Means clustering
- New customer prediction

---

# Technologies Used

- Python
- pandas
- scikit-learn
- KMeans Clustering
- StandardScaler
- Visual Studio Code

---

# Dataset Features

| Feature | Description |
|---|---|
| tenure | Number of months customer stayed |
| monthly_charges | Monthly bill amount |
| total_charges | Total amount paid |
| contract | Contract type |

---

# Contract Encoding

| Contract Type | Encoded Value |
|---|---|
| month-to-month | 0 |
| one-year | 1 |
| two-year | 2 |

---

# Project Workflow

1. Create dataset
2. Encode categorical data
3. Apply feature scaling
4. Run elbow method
5. Train K-Means model
6. Generate clusters
7. Predict new customer cluster

---

# Elbow Method

The elbow method was used to determine the optimal number of clusters.

Based on inertia values, K = 3 was selected as the optimal number of clusters.

---

# Cluster Interpretation

| Cluster | Description |
|---|---|
| Cluster 0 | Medium-value customers |
| Cluster 1 | Premium long-term customers |
| Cluster 2 | New or low-tenure customers |

---

# How to Run the Project

## Install Required Libraries

```bash
pip install pandas scikit-learn
```

## Run the Python File

```bash
python customer_segmentation.py
```

---

# Expected Output

The program displays:
- Original dataset
- Encoded dataset
- Scaled features
- Elbow method inertia values
- Cluster assignments
- Cluster centers
- New customer prediction

---

# Learning Outcomes

This project helps understand:
- Data preprocessing
- Feature scaling
- K-Means clustering
- Elbow method
- Customer segmentation
- Machine learning workflow

---

# Author

 Azaz Ahmed