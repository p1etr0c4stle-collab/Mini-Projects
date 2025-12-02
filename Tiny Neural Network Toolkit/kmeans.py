import numpy as np

def cluster(k, data, max_iter=100):
    """
    Perform k-means clustering on the given dataset.

    Parameters:
        k (int): Number of clusters.
        data (numpy.ndarray): Dataset to cluster, shape (n_samples, n_features).
        max_iter (int): Maximum number of iterations.

    Returns:
        tuple:
            - centroids (numpy.ndarray): Final centroids, shape (k, n_features).
            - labels (numpy.ndarray): Cluster labels for each data point, shape (n_samples,).
    """
    
    n_samples, n_features = data.shape

    # Randomly initialize centroids by selecting k samples)
    indices = np.random.choice(n_samples, size=k, replace=False)
    centroids = data[indices]

    for _ in range(max_iter):
        # Compute distances between each data point and each centroid
        # Resulting shape: (n_samples, k)
        distances = np.linalg.norm(data[:, np.newaxis] - centroids, axis=2)

        # Assign each point to the closest centroid
        labels = np.argmin(distances, axis=1)

        # Compute new centroids; mean of points in each cluster
        new_centroids = np.array([
            data[labels == i].mean(axis=0) if np.any(labels == i) else centroids[i]
            for i in range(k)
        ])

        # Check for convergence (centroid positions stop changing)
        if np.allclose(centroids, new_centroids):
            break

        centroids = new_centroids

    return centroids, labels
