# ==========================================
# Customer Segmentation Using K-Means
# ==========================================

# Import Libraries
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans

# ------------------------------------------
# Create output folder if it doesn't exist
# ------------------------------------------
os.makedirs("output", exist_ok=True)

# ------------------------------------------
# Load Dataset
# ------------------------------------------
file_path = "dataset/Mall_Customers.csv"

try:
    data = pd.read_csv(file_path)
except FileNotFoundError:
    print("Dataset not found!")
    print("Place Mall_Customers.csv inside the dataset folder.")
    exit()

print("\n========== CUSTOMER DATA ==========\n")
print(data.head())

print("\n========== DATA INFORMATION ==========\n")
print(data.info())

print("\n========== STATISTICS ==========\n")
print(data.describe())

# ------------------------------------------
# Select Features
# ------------------------------------------
X = data[['Annual Income (k$)', 'Spending Score (1-100)']]

# ------------------------------------------
# Apply K-Means Clustering
# ------------------------------------------
kmeans = KMeans(n_clusters=5, random_state=42)

data['Cluster'] = kmeans.fit_predict(X)

print("\n========== CLUSTERED DATA ==========\n")
print(data.head())

# ------------------------------------------
# Save Clustered Data
# ------------------------------------------
output_csv = "output/clustered_customers.csv"
data.to_csv(output_csv, index=False)

print(f"\nClustered data saved to: {output_csv}")

# ------------------------------------------
# Plot Customer Segments
# ------------------------------------------
plt.figure(figsize=(10,7))

sns.scatterplot(
    data=data,
    x='Annual Income (k$)',
    y='Spending Score (1-100)',
    hue='Cluster',
    palette='Set2',
    s=120
)

# Plot Cluster Centers
centers = kmeans.cluster_centers_

plt.scatter(
    centers[:,0],
    centers[:,1],
    c='red',
    s=250,
    marker='X',
    label='Centroids'
)

plt.title("Customer Segmentation using K-Means", fontsize=16)
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score")
plt.legend()

plt.grid(True)

image_path = "output/customer_segments.png"
plt.savefig(image_path)

plt.show()

print(f"\nGraph saved to: {image_path}")

print("\n===================================")
print("PROJECT COMPLETED SUCCESSFULLY!")
print("===================================")