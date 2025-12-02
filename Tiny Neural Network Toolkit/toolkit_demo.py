"""
Tiny Neural Network Toolkit - Demo Script

This demo script demonstrates the full pipeline:
1. Load messy CSV
2. Clean it using cleaner.py
3. Run tiny regression
4. Run tiny k-means
5. Compare with sklearn
6. Print a tiny summary
"""

import numpy as np
import pandas as pd
from cleaner import load_csv, drop_bad_rows, enforce_types, save_clean_csv
from regression import LinearRegressionTiny, compare_with_sklearn
from kmeans import cluster


def generate_sample_data(n_samples=100, save_path="messy_sample_data.csv"):
    """Generate a sample messy dataset for demonstration purposes."""
    np.random.seed(42)
    
    # Create some correlated features
    feature1 = np.random.randn(n_samples) * 10 + 50
    feature2 = feature1 * 0.5 + np.random.randn(n_samples) * 5 + 25
    feature3 = np.random.randn(n_samples) * 8 + 30
    
    # Create target variable with some noise
    target = feature1 * 2.5 + feature2 * 1.3 + np.random.randn(n_samples) * 5 + 100
    
    # Create messy data with missing values, wrong types, extra columns
    data = {
        'Feature1': feature1,
        'Feature2': feature2,
        'Feature3': feature3,
        'Target': target,
        'Category': np.random.choice(['A', 'B', 'C'], n_samples)
    }
    
    df = pd.DataFrame(data)
    
    # Make it messy: add some missing values, type issues
    df.loc[10:12, 'Feature1'] = np.nan
    df.loc[20:21, 'Feature2'] = 'invalid'
    df.loc[30:31, 'Feature3'] = ''
    
    # Save to CSV
    df.to_csv(save_path, index=False)
    print(f"Generated sample messy data at {save_path}")
    return save_path


def main(csv_path=None):
    """Main demo pipeline."""
    print("=" * 60)
    print("TINY NEURAL NETWORK TOOLKIT - DEMO")
    print("=" * 60)
    print()
    
    # Step 1: Load messy CSV
    print("STEP 1: Loading CSV...")
    print("-" * 60)
    if csv_path is None:
        print("No CSV path provided. Generating sample data...")
        csv_path = generate_sample_data()
        print()
    
    try:
        df = load_csv(csv_path)
    except FileNotFoundError:
        print(f"Error: File '{csv_path}' not found.")
        print("Generating sample data instead...")
        csv_path = generate_sample_data()
        df = load_csv(csv_path)
    except Exception as e:
        print(f"Error loading CSV: {e}")
        return
    
    print()
    
    # Step 2: Clean the data
    print("STEP 2: Cleaning data...")
    print("-" * 60)
    df = drop_bad_rows(df)
    print()
    
    # Infer schema (numeric columns become float64)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    schema = {col: 'float64' for col in numeric_cols}
    
    # Also handle string columns if any
    string_cols = df.select_dtypes(include=['object']).columns.tolist()
    for col in string_cols:
        # Try to convert to numeric first
        if col not in schema:
            # If conversion fails, keep as string
            if df[col].dtype == 'object':
                schema[col] = 'string'
    
    df = enforce_types(df, schema)
    print()
    
    # Save cleaned data
    cleaned_path = csv_path.replace('.csv', '_cleaned.csv')
    save_clean_csv(df, cleaned_path)
    print()
    
    # Step 3: Prepare data for ML models
    print("STEP 3: Preparing data for ML models...")
    print("-" * 60)
    
    # Find numeric columns (excluding target if it exists)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    if len(numeric_cols) < 2:
        print("Warning: Not enough numeric columns for regression. Using all numeric columns.")
        X = df[numeric_cols].values
        y = None
    else:
        # Use last column as target if possible
        target_col = numeric_cols[-1]
        feature_cols = numeric_cols[:-1]
        
        # Remove rows with NaN in features or target
        X = df[feature_cols].values
        y = df[target_col].values
        
        # Remove rows with any NaN
        valid_mask = ~(np.isnan(X).any(axis=1) | np.isnan(y))
        X = X[valid_mask]
        y = y[valid_mask]
        
        print(f"Using features: {feature_cols}")
        print(f"Using target: {target_col}")
        print(f"Valid samples: {len(X)}")
    
    print()
    
    # Step 4: Run tiny regression
    if y is not None and len(X) > 0:
        print("STEP 4: Running Tiny Regression...")
        print("-" * 60)
        
        # Normalize features for better convergence
        X_normalized = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)
        
        model = LinearRegressionTiny()
        model.fit(X_normalized, y, lr=0.01)
        predictions = model.predict(X_normalized)
        
        # Calculate simple metrics
        mse = np.mean((predictions - y) ** 2)
        rmse = np.sqrt(mse)
        
        print(f"Model weights: {model.weights}")
        print(f"Model bias: {model.bias:.4f}")
        print(f"RMSE: {rmse:.4f}")
        print()
        
        # Compare with sklearn
        print("STEP 5: Comparing with sklearn...")
        print("-" * 60)
        compare_with_sklearn(X_normalized, y)
        print()
    else:
        print("STEP 4: Skipping regression (insufficient data)")
        print()
        print("STEP 5: Skipping sklearn comparison (insufficient data)")
        print()
    
    # Step 6: Run tiny k-means
    print("STEP 6: Running Tiny K-Means Clustering...")
    print("-" * 60)
    
    if len(X) > 0:
        # Use first few features for clustering if we have many
        clustering_data = X[:, :min(3, X.shape[1])]
        
        # Normalize for clustering
        clustering_data = (clustering_data - clustering_data.mean(axis=0)) / (clustering_data.std(axis=0) + 1e-8)
        
        k = min(3, len(X) // 10 + 1)  # Adaptive k
        k = max(2, k)  # At least 2 clusters
        
        print(f"Clustering {len(clustering_data)} samples into {k} clusters...")
        centroids, labels = cluster(k, clustering_data, max_iter=100)
        
        # Print cluster summary
        print(f"\nClustering complete!")
        print(f"Number of clusters: {k}")
        print(f"Centroid shapes: {centroids.shape}")
        
        # Cluster distribution
        unique, counts = np.unique(labels, return_counts=True)
        print("\nCluster distribution:")
        for cluster_id, count in zip(unique, counts):
            print(f"  Cluster {cluster_id}: {count} samples")
        
        print()
    else:
        print("Skipping clustering (insufficient data)")
        print()
    
    # Final Summary
    print("=" * 60)
    print("FINAL SUMMARY")
    print("=" * 60)
    print(f"Original CSV: {csv_path}")
    print(f"Cleaned CSV: {cleaned_path}")
    print(f"Total samples processed: {len(df)}")
    if len(X) > 0:
        print(f"Samples used for ML: {len(X)}")
        if y is not None:
            print(f"Features: {X.shape[1]}")
            print(f"Target range: [{y.min():.2f}, {y.max():.2f}]")
    print()
    print("Pipeline complete! ✓")
    print("=" * 60)


if __name__ == "__main__":
    import sys
    
    # Allow user to specify CSV path as command line argument
    csv_path = sys.argv[1] if len(sys.argv) > 1 else None
    
    main(csv_path)

