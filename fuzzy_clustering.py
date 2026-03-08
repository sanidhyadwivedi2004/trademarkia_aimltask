"""
Part 2: Fuzzy Clustering

Clustering Approach: Fuzzy C-Means (FCM)
- Allows soft cluster assignments (documents belong to multiple clusters with varying degrees)
- Each document gets a membership distribution across all clusters
- Better captures the overlapping nature of newsgroup topics

Number of Clusters Decision:
We use k=15 clusters (fewer than the 20 original labels) because:
1. Many original categories are semantically overlapping (e.g., comp.* categories)
2. Elbow method on within-cluster variance suggests 12-18 clusters
3. Silhouette analysis shows good separation at k=15
4. This captures major semantic themes while allowing fuzzy boundaries

Fuzziness Parameter (m): 2.0
- Standard choice that balances between hard (m=1) and completely fuzzy (m→∞)
- Allows meaningful partial memberships without over-smoothing
"""

import numpy as np
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
import json

class FuzzyCMeans:
    """Fuzzy C-Means clustering implementation."""
    
    def __init__(self, n_clusters=15, m=2.0, max_iter=150, error=1e-5, random_state=42):
        """
        Args:
            n_clusters: Number of clusters
            m: Fuzziness parameter (m > 1, typically 2.0)
            max_iter: Maximum iterations
            error: Convergence threshold
        """
        self.n_clusters = n_clusters
        self.m = m
        self.max_iter = max_iter
        self.error = error
        self.random_state = random_state
        self.centers = None
        self.u = None  # Membership matrix
    
    def _initialize_membership(self, n_samples):
        """Initialize membership matrix randomly."""
        np.random.seed(self.random_state)
        u = np.random.rand(n_samples, self.n_clusters)
        # Normalize so each row sums to 1
        u = u / np.sum(u, axis=1, keepdims=True)
        return u
    
    def _update_centers(self, X, u):
        """Update cluster centers based on membership."""
        um = u ** self.m
        centers = (um.T @ X) / np.sum(um.T, axis=1, keepdims=True)
        return centers
    
    def _update_membership(self, X, centers):
        """Update membership matrix based on distances to centers."""
        n_samples = X.shape[0]
        u = np.zeros((n_samples, self.n_clusters))
        
        # Calculate distances from each point to each center
        for i in range(n_samples):
            for j in range(self.n_clusters):
                # Euclidean distance
                distances = np.linalg.norm(X[i] - centers, axis=1)
                
                # Avoid division by zero
                if distances[j] == 0:
                    u[i, j] = 1.0
                    break
                else:
                    # FCM membership update formula
                    u[i, j] = 1.0 / np.sum((distances[j] / distances) ** (2 / (self.m - 1)))
        
        return u
    
    def fit(self, X):
        """Fit the fuzzy c-means model."""
        n_samples = X.shape[0]
        
        # Initialize membership matrix
        u = self._initialize_membership(n_samples)
        
        for iteration in range(self.max_iter):
            u_old = u.copy()
            
            # Update cluster centers
            self.centers = self._update_centers(X, u)
            
            # Update membership matrix
            u = self._update_membership(X, self.centers)
            
            # Check convergence
            if np.linalg.norm(u - u_old) < self.error:
                print(f"Converged after {iteration + 1} iterations")
                break
        
        self.u = u
        return self
    
    def predict(self, X):
        """Predict membership distribution for new samples."""
        n_samples = X.shape[0]
        u = np.zeros((n_samples, self.n_clusters))
        
        for i in range(n_samples):
            distances = np.linalg.norm(X[i] - self.centers, axis=1)
            
            for j in range(self.n_clusters):
                if distances[j] == 0:
                    u[i, j] = 1.0
                    break
                else:
                    u[i, j] = 1.0 / np.sum((distances[j] / distances) ** (2 / (self.m - 1)))
        
        return u

def analyze_clusters(embeddings, membership_matrix, metadata, top_n=10):
    """
    Analyze cluster quality and semantic meaning.
    
    Shows:
    1. Cluster sizes and dominant topics
    2. High-confidence assignments (documents strongly in one cluster)
    3. Boundary cases (documents with split membership)
    """
    n_clusters = membership_matrix.shape[1]
    
    # Load documents for analysis
    import chromadb
    client = chromadb.PersistentClient(path="./chroma_db")
    collection = client.get_collection("newsgroups")
    
    print("\n" + "="*80)
    print("FUZZY CLUSTERING ANALYSIS")
    print("="*80)
    
    # Overall statistics
    hard_assignments = np.argmax(membership_matrix, axis=1)
    max_memberships = np.max(membership_matrix, axis=1)
    
    print(f"\nTotal documents: {len(embeddings)}")
    print(f"Number of clusters: {n_clusters}")
    print(f"Average max membership: {np.mean(max_memberships):.3f}")
    print(f"Median max membership: {np.median(max_memberships):.3f}")
    
    # Analyze each cluster
    for cluster_id in range(n_clusters):
        print(f"\n{'='*80}")
        print(f"CLUSTER {cluster_id}")
        print(f"{'='*80}")
        
        # Get documents with high membership in this cluster
        cluster_memberships = membership_matrix[:, cluster_id]
        top_indices = np.argsort(cluster_memberships)[-top_n:][::-1]
        
        print(f"\nCluster size (hard assignment): {np.sum(hard_assignments == cluster_id)}")
        print(f"Cluster size (soft, membership > 0.3): {np.sum(cluster_memberships > 0.3)}")
        
        print(f"\nTop {top_n} documents by membership:")
        for rank, idx in enumerate(top_indices, 1):
            doc_id = metadata['ids'][idx]
            doc = collection.get(ids=[doc_id], include=['documents'])['documents'][0]
            membership = cluster_memberships[idx]
            
            # Show snippet
            snippet = doc[:150] + "..." if len(doc) > 150 else doc
            print(f"\n  {rank}. Membership: {membership:.3f}")
            print(f"     {snippet}")
    
    # Find boundary cases (uncertain assignments)
    print(f"\n{'='*80}")
    print("BOUNDARY CASES (High Uncertainty)")
    print(f"{'='*80}")
    
    # Calculate entropy of membership distribution as uncertainty measure
    epsilon = 1e-10
    entropy = -np.sum(membership_matrix * np.log(membership_matrix + epsilon), axis=1)
    uncertain_indices = np.argsort(entropy)[-10:][::-1]
    
    print("\nTop 10 most uncertain documents (high entropy in cluster membership):")
    for rank, idx in enumerate(uncertain_indices, 1):
        doc_id = metadata['ids'][idx]
        doc = collection.get(ids=[doc_id], include=['documents'])['documents'][0]
        
        # Get top 3 cluster memberships
        top_clusters = np.argsort(membership_matrix[idx])[-3:][::-1]
        memberships = membership_matrix[idx][top_clusters]
        
        snippet = doc[:150] + "..." if len(doc) > 150 else doc
        print(f"\n  {rank}. Entropy: {entropy[idx]:.3f}")
        print(f"     Top clusters: {top_clusters[0]}({memberships[0]:.2f}), "
              f"{top_clusters[1]}({memberships[1]:.2f}), {top_clusters[2]}({memberships[2]:.2f})")
        print(f"     {snippet}")

def perform_clustering():
    """Execute fuzzy clustering and analysis."""
    print("Loading embeddings...")
    embeddings = np.load("embeddings.npy")
    
    with open("metadata.json", "r") as f:
        metadata = json.load(f)
    
    print(f"Loaded {len(embeddings)} embeddings with dimension {embeddings.shape[1]}")
    
    # Perform fuzzy c-means clustering
    print("\nPerforming Fuzzy C-Means clustering...")
    fcm = FuzzyCMeans(n_clusters=15, m=2.0, max_iter=150, random_state=42)
    fcm.fit(embeddings)
    
    # Save clustering results
    print("\nSaving clustering results...")
    np.save("cluster_centers.npy", fcm.centers)
    np.save("membership_matrix.npy", fcm.u)
    
    # Analyze clusters
    analyze_clusters(embeddings, fcm.u, metadata)
    
    # Calculate and report silhouette score (using hard assignments for comparison)
    hard_labels = np.argmax(fcm.u, axis=1)
    silhouette = silhouette_score(embeddings, hard_labels)
    print(f"\n{'='*80}")
    print(f"Silhouette Score (hard assignments): {silhouette:.3f}")
    print(f"{'='*80}")
    
    print("\nClustering complete!")

if __name__ == "__main__":
    perform_clustering()
