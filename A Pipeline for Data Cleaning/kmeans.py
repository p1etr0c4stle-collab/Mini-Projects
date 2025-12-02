# To show that the cleaned data is usable in an ML algorithm.

import numpy as np


def _initialize_centroids(X, k, rng):
    indices = rng.choice(X.shape[0], size=k, replace=False)
    return X[indices].copy()


def _assign_clusters(X, centroids):
    distances = np.linalg.norm(X[:, None, :] - centroids[None, :, :], axis=2)
    return distances.argmin(axis=1)


def _update_centroids(X, labels, k):
    centroids = []
    for cluster_id in range(k):
        members = X[labels == cluster_id]
        if len(members) == 0:
            centroids.append(np.full(X.shape[1], np.nan, dtype=float))
        else:
            centroids.append(members.mean(axis=0))
    return np.vstack(centroids)


def _converged(old_centroids, new_centroids, tol):
    shift = np.linalg.norm(new_centroids - old_centroids)
    return shift <= tol


def kmeans(X, k=3, max_iters=100, tol=1e-4, random_state=None):
    if k <= 0:
        raise ValueError("k must be positive")
    if X.ndim != 2:
        raise ValueError("X must be a 2D array of shape (n_samples, n_features)")
    if X.shape[0] < k:
        raise ValueError("Number of samples must be at least k")

    rng = np.random.default_rng(random_state)
    centroids = _initialize_centroids(X, k, rng)

    for iteration in range(1, max_iters + 1):
        labels = _assign_clusters(X, centroids)
        new_centroids = _update_centroids(X, labels, k)

        empty_clusters = np.where(np.isnan(new_centroids).any(axis=1))[0]
        if len(empty_clusters) > 0:
            replacement = _initialize_centroids(X, len(empty_clusters), rng)
            new_centroids[empty_clusters] = replacement

        if _converged(centroids, new_centroids, tol):
            centroids = new_centroids
            break

        centroids = new_centroids

    inertia = np.sum((X - centroids[labels]) ** 2)
    return {
        "centroids": centroids,
        "labels": labels,
        "inertia": inertia,
        "iterations": iteration,
    }
