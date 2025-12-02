import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

data = np.array([
    [22, 2000, 120],
    [25, 2200, 150],
    [30, 4000, 250],
    [40, 8000, 400],
    [50, 10000, 450],
    [48, 9500, 420],
])



def init_centroids(X, K):
    # Randomly select K data points as initial centroids
    num_rows = X.shape[0]
    random_indices = np.random.choice(num_rows, size=K, replace=False)
    centroids = X[random_indices]
    return centroids


def assign_clusters(X, centroids):
    # Assign each point to nearest centroid
    distances = np.linalg.norm(X[:, np.newaxis] - centroids, axis=2)
    labels = np.argmin(distances, axis=1)
    return labels

# Hint: One of the essential functions in NumPy's linear algebra module,
#  linalg, is the norm function. The linalg. norm function allows us
#  to calculate vector and matrix norms efficiently.

def update_centroids(X, labels, K):
    # Update centroids as the mean of assigned points; Compute mean for each cluster
    new_centroids = np.zeros((K, X.shape[1]))
    for k in range(K):
        cluster_points = X[labels == k]
        if len(cluster_points) > 0:
            new_centroids[k] = np.mean(cluster_points, axis=0)
    return new_centroids

# Hint: The storing and comparison of old centroids happens
#  outside update_centroids(), inside the main K-Means loop,
#  because update_centroids()’s only job is to comput
#  the new centroids — not to decide when to stop.

def has_converged(old_centroids, new_centroids, tol=1e-4):
    # Check if centroids have changed within a tolerance level
    return np.allclose(old_centroids, new_centroids, atol=tol)


def kmeans(X, K, max_iters):
    # Runs the K-Means algorithm for one fixed value of K,
    #  and stops when the centroids stop changing.

    centroids = init_centroids(X, K)
    for i in range(max_iters):
        labels = assign_clusters(X, centroids)
        new_centroids = update_centroids(X, labels, K)
        if has_converged(centroids, new_centroids):
            break
        centroids = new_centroids
    wcss = np.sum((X - centroids[labels])**2)
    return centroids, labels, wcss



# Sample and Test
np.random.seed(42) # locks in the random number generator’s starting point — think of it as fixing the “dice roll order.”
# Without it, every time you run your script, the random numbers (and thus your synthetic data) will be different.
# With it, NumPy will generate the exact same random numbers every run, making your results reproducible.


n_features = 3
n_per_group = 80      # points per cluster -> ~240 total
std = [4, 1500, 80]   # spread for age, income, spending

mean1 = [25, 2500, 200]
mean2 = [40, 6000, 350]
mean3 = [55, 10000, 500]

group1 = np.random.normal(loc=mean1, scale=std, size=(n_per_group, n_features))
group2 = np.random.normal(loc=mean2, scale=std, size=(n_per_group, n_features))
group3 = np.random.normal(loc=mean3, scale=std, size=(n_per_group, n_features))

X = np.vstack((group1, group2, group3))

# clean up unrealistic values
X[:, 0] = np.clip(X[:, 0], 18, 80)         # age
X[:, 1] = np.clip(X[:, 1], 0, None)        # income
X[:, 2] = np.clip(X[:, 2], 0, None)        # spending



K = 3
centroids, labels, wcss = kmeans(X, K, max_iters=100)

# Cluster points looks like this: [age, income, spending]

for k in range(K):
    cluster_points = X[labels == k]
    plt.scatter(cluster_points[:, 1], cluster_points[:, 2], label=f'Cluster {k+1}')
plt.scatter(centroids[:, 1], centroids[:, 2], c='black', marker='X', s=200, label='Centroids')

plt.xlabel('Income')
plt.ylabel('Spending Score')
plt.title('Customer Segments (2D View)')
plt.legend()
plt.show()

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
for k in range(K):
    cluster_points = X[labels == k]
    ax.scatter(cluster_points[:, 0], cluster_points[:, 1], cluster_points[:, 2], label=f'Cluster {k+1}')

ax.scatter(centroids[:, 0], centroids[:, 1], centroids[:, 2], c='black', marker='X', s=200, label='Centroids')
ax.set_xlabel('Age')
ax.set_ylabel('Income')
ax.set_zlabel('Spending')
ax.set_title('Customer Segments (3D View)')
ax.legend()
plt.show()

    