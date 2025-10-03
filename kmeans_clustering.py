import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)

## --------------------------------------------------------
## STEP 0: Setup, Data Loading, and Preprocessing
## --------------------------------------------------------

print("--- Step 0: Data Loading and Preprocessing ---")

# 1. Load the Dataset
try:
    df = pd.read_csv('Mall_Customers.csv')
    print("Dataset loaded successfully.")
except FileNotFoundError:
    print("ERROR: 'Mall_Customers.csv' not found. Please ensure the file is in the correct path.")
    exit()

# Display initial data info
print("\nFirst 5 rows of the dataset:")
print(df.head())

# We will use 'Annual Income (k$)' (index 3) and 'Spending Score (1-100)' (index 4) for clustering.
# K-Means works best with numerical data, and these two features often yield distinct clusters.
X = df.iloc[:, [3, 4]].values

# 2. Scaling (Crucial for K-Means)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("\nData scaled successfully (using Income and Spending Score).")

## --------------------------------------------------------
## STEP 1: Use the Elbow Method to find optimal K
## --------------------------------------------------------

print("\n--- Step 1: Finding Optimal K (Elbow Method) ---")

wcss = [] # Within-Cluster Sum of Squares
max_k = 11

for i in range(1, max_k):
    # n_init='auto' is recommended in newer scikit-learn versions
    kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42, n_init='auto')
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

# Plot the Elbow Graph
plt.figure(figsize=(10, 6))
plt.plot(range(1, max_k), wcss, marker='o', linestyle='--', color='blue')
plt.title('The Elbow Method to Find Optimal K')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('WCSS (Inertia)')
plt.xticks(range(1, max_k))
plt.grid(True)
plt.show()

# Based on the typical result for this dataset, we'll choose K=5.
# NOTE: You should visually confirm this from the plot.
optimal_k = 5
print(f"Optimal K selected based on the Elbow plot: K = {optimal_k}")

## --------------------------------------------------------
## STEP 2 & 3: Fit K-Means, Assign Labels, and Visualize
## --------------------------------------------------------

print("\n--- Step 2 & 3: Fit Model, Assign Labels, and Visualize ---")

# 1. Fit K-Means with the optimal K
kmeans_final = KMeans(n_clusters=optimal_k, init='k-means++', random_state=42, n_init='auto')
y_kmeans = kmeans_final.fit_predict(X_scaled)

# 2. Add cluster labels to the original DataFrame
df['Cluster'] = y_kmeans
print(f"Clustering completed. Labels assigned to {optimal_k} clusters.")
print("\nCluster counts:")
print(df['Cluster'].value_counts().sort_index())

# 3. Visualize Clusters with Color-Coding
plt.figure(figsize=(12, 8))

# Scatter plot each cluster
for i in range(optimal_k):
    plt.scatter(
        X_scaled[y_kmeans == i, 0], # Scaled Annual Income
        X_scaled[y_kmeans == i, 1], # Scaled Spending Score
        s = 100,
        label = f'Cluster {i}'
    )

# Plot the Centroids
plt.scatter(
    kmeans_final.cluster_centers_[:, 0],
    kmeans_final.cluster_centers_[:, 1],
    s = 300,
    c = 'yellow',
    marker = 'X', # Centroid marker shape
    edgecolor='black',
    label = 'Centroids'
)

plt.title(f'K-Means Clustering (K={optimal_k}) of Mall Customers')
plt.xlabel('Scaled Annual Income (k$)')
plt.ylabel('Scaled Spending Score (1-100)')
plt.legend()
plt.grid(True)
plt.show()

## --------------------------------------------------------
## STEP 4: Evaluate Clustering using Silhouette Score
## --------------------------------------------------------

print("\n--- Step 4: Evaluate Clustering ---")

# Calculate the Silhouette Score
score = silhouette_score(X_scaled, y_kmeans)

print(f"The Silhouette Score for K={optimal_k} is: {score:.4f}")
# A score closer to +1 indicates a better-defined and well-separated clustering.

# Display a brief summary of a sample cluster (Cluster 4, often the 'Target' customers)
print("\nDescriptive Statistics for Cluster 4 (Example):")
print(df[df['Cluster'] == 4].describe().T)

print("\nTask Complete!")