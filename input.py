# Customer Segmentation Using K-Means Clustering 

# Import Libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

import warnings
warnings.filterwarnings('ignore')

print("Libraries imported successfully!")


# Load Dataset

url = "https://raw.githubusercontent.com/krishnaik06/DBSCAN-Algorithm/master/Mall_Customers.csv"
df = pd.read_csv(url)
df.head()


# Explore Data

df.info()
df.describe()
sns.pairplot(df[['Annual Income (k$)','Spending Score (1-100)']])
plt.show()


# Preprocess (Scaling)

scaler = StandardScaler()
scaled_features = scaler.fit_transform(df[['Annual Income (k$)', 'Spending Score (1-100)']])


# Elbow Method — Choose Number of Clusters

wcss = []
for k in range(1, 11):
    model = KMeans(n_clusters=k, init='k-means++', random_state=42)
    model.fit(scaled_features)
    wcss.append(model.inertia_)

plt.plot(range(1,11), wcss, marker='o')
plt.title('Elbow Method')
plt.xlabel('Number of Clusters')
plt.ylabel('WCSS')
plt.show()


# Fit K-Means Clustering

k = 5
kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42)
labels = kmeans.fit_predict(scaled_features)

df['Cluster'] = labels


# Visualize Segments

plt.figure(figsize=(8,6))
sns.scatterplot(x=df['Annual Income (k$)'],
                y=df['Spending Score (1-100)'],
                hue=df['Cluster'], palette='viridis')
plt.title('Customer Segments (K = 5)')
plt.show()

centroids = scaler.inverse_transform(kmeans.cluster_centers_)
print("Cluster centroids (Annual Income, Spending Score):")
print(centroids)


# Inspect Cluster Profiles

for i in range(k):
    print(f"Cluster {i} count:", len(df[df['Cluster']==i]))
    print(df[df['Cluster']==i][['Annual Income (k$)', 'Spending Score (1-100)']].describe(), "\n")
  

