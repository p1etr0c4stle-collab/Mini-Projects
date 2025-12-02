# pipeline.py
# Main file that runs and connects all components of the data cleaning pipeline

import numpy as np
import pandas as pd
import sys
import os
from typing import Tuple, Optional

# Import modules
from cleaner import row_consistency, column_cleansing, data_type_manager, encoding_fixer
from kmeans import kmeans
from linreg import LinearRegressionScratch
from csp_ac3 import ac3, backtracking_search


def read_csv(path: str) -> pd.DataFrame:
    """Read CSV file using pandas."""
    try:
        return pd.read_csv(path)
    except Exception as e:
        print(f"Error reading CSV: {e}")
        sys.exit(1)


def clean_data(df: pd.DataFrame, file_path: str) -> pd.DataFrame:
    """
    Clean data using cleaner.py functions.
    First applies row consistency, then column cleansing, then data type management.
    """
    # Apply row consistency by reading the file
    clean_rows = row_consistency(file_path)
    df = pd.DataFrame(clean_rows)
    
    # Apply column cleansing (needs file path)
    df = column_cleansing(file_path)
    
    # Apply data type management
    df = data_type_manager(df)
    
    return df


def to_arrays(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert cleaned dataframe to numeric arrays X and y.
    X: all numeric feature columns
    y: last numeric column (target variable)
    """
    # Select only numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    if len(numeric_cols) == 0:
        raise ValueError("No numeric columns found in cleaned data")
    
    if len(numeric_cols) == 1:
        # Only one numeric column - use it as both X and y (for demonstration)
        X = df[numeric_cols].values
        y = df[numeric_cols].values.flatten()
    else:
        # Use all but last numeric column as X, last as y
        X = df[numeric_cols[:-1]].values
        y = df[numeric_cols[-1]].values
    
    # Remove any remaining NaN or inf values
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Ensure y is 1D
    if y.ndim > 1:
        y = y.flatten()
    
    return X, y


def save_arrays(X: np.ndarray, y: np.ndarray, X_path: str = "X_array.npy", y_path: str = "y_array.npy"):
    """Save X and y arrays to disk."""
    np.save(X_path, X)
    np.save(y_path, y)
    print(f"[INFO] Saved arrays: {X_path}, {y_path}")


def load_demo_csp():
    """
    Load a demo CSP for testing AC-3 and MRV.
    Returns: variables, domains, arcs, constraints function
    """
    # Toy CSP from csp_ac3.py demo:
    # Variables: A, B, C
    # Domains: {1,2,3} each
    # Constraints: A != B, B != C, A < C
    variables = ["A", "B", "C"]
    domains = {v: [1, 2, 3] for v in variables}
    arcs = [(a, b) for a in variables for b in variables if a != b]
    
    def constraints(xi, vi, xj, vj):
        # enforce A != B, B != C, A < C
        if {xi, xj} == {"A", "B"}:
            return vi != vj
        if {xi, xj} == {"B", "C"}:
            return vi != vj
        if {xi, xj} == {"A", "C"}:
            if xi == "A" and xj == "C":
                return vi < vj
            if xi == "C" and xj == "A":
                return vj < vi
        return True
    
    return variables, domains, arcs, constraints


def compute_mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Mean Squared Error."""
    return np.mean((y_true - y_pred) ** 2)


def pipeline(csv_path: Optional[str] = None):
    """
    Main pipeline function that runs the complete data cleaning and analysis workflow.
    
    Steps:
    1. Clean data using cleaner.py
    2. Convert to numeric arrays
    3. Run K-means clustering
    4. Run linear regression
    5. Run CSP checks (AC-3 + MRV)
    6. Print sanity report
    """
    # Get CSV path
    if csv_path is None:
        if len(sys.argv) > 1:
            csv_path = sys.argv[1]
        else:
            csv_path = input("Enter CSV file path: ")
    
    if not os.path.exists(csv_path):
        print(f"Error: File not found: {csv_path}")
        sys.exit(1)
    
    print("=" * 60)
    print("DATA CLEANING PIPELINE")
    print("=" * 60)
    
    # 1. CLEANING for cleaner.py
    print("\n[Step 1] Cleaning data...")
    df = read_csv(csv_path)
    df_clean = clean_data(df, csv_path)
    
    # Save cleaned data
    df_clean.to_csv("cleaned_data.csv", index=False)
    print("[INFO] Cleaned data saved to cleaned_data.csv")
    
    # Convert to arrays
    X, y = to_arrays(df_clean)
    save_arrays(X, y)
    
    # 2. K-MEANS for kmeans.py
    print("\n[Step 2] Running K-means clustering...")
    try:
        # Ensure we have enough samples for k=3
        k = min(3, X.shape[0])
        if k < 1:
            raise ValueError("Not enough samples for clustering")
        
        kmeans_result = kmeans(X, k=k, random_state=42)
        clusters = kmeans_result["labels"]
        print(f"[INFO] K-means completed: {len(np.unique(clusters))} clusters")
    except Exception as e:
        print(f"[WARNING] K-means failed: {e}")
        clusters = None
        kmeans_result = None
    
    # 3. LINEAR REGRESSION (FROM SCRATCH) for linreg.py
    print("\n[Step 3] Running linear regression...")
    try:
        # Ensure X and y have compatible shapes
        if X.shape[0] != y.shape[0]:
            raise ValueError(f"Shape mismatch: X has {X.shape[0]} samples, y has {y.shape[0]}")
        
        model = LinearRegressionScratch(learning_rate=0.01, n_iterations=1000)
        model.fit(X, y)
        preds = model.predict(X)
        mse = model.mse(y, preds)
        print(f"[INFO] Linear regression completed: MSE = {mse:.4f}")
    except Exception as e:
        print(f"[WARNING] Linear regression failed: {e}")
        mse = None
        preds = None
    
    # 4. CSP CHECKS for csp_ac3.py
    print("\n[Step 4] Running CSP checks (AC-3 + MRV)...")
    try:
        variables, domains, arcs, constraints = load_demo_csp()
        
        # Run AC-3
        domains_copy = {k: v.copy() for k, v in domains.items()}
        ac3_success = ac3(arcs, domains_copy, constraints)
        domains_after_ac3 = domains_copy
        
        # Run backtracking with MRV
        solution = backtracking_search(variables, domains, constraints, arcs)
        
        print(f"[INFO] AC-3 completed: {'Success' if ac3_success else 'Failed'}")
        print(f"[INFO] MRV solution found: {solution is not None}")
    except Exception as e:
        print(f"[WARNING] CSP checks failed: {e}")
        domains_after_ac3 = None
        solution = None
        ac3_success = False
    
    # 5. REPORT
    print("\n" + "=" * 60)
    print("SANITY REPORT")
    print("=" * 60)
    print(f"Cleaned data shape: {X.shape}")
    print(f"Target variable shape: {y.shape}")
    
    if clusters is not None:
        unique_clusters = np.unique(clusters)
        print(f"K-means clusters: {len(unique_clusters)} unique clusters")
        print(f"  Cluster distribution: {dict(zip(*np.unique(clusters, return_counts=True)))}")
    else:
        print("K-means clusters: Failed")
    
    if mse is not None:
        print(f"Linear regression MSE: {mse:.6f}")
    else:
        print("Linear regression MSE: Failed")
    
    if domains_after_ac3 is not None:
        print(f"AC-3 domains: {domains_after_ac3}")
        print(f"AC-3 consistency: {'Maintained' if ac3_success else 'Failed'}")
    else:
        print("AC-3 domains: Failed")
    
    if solution is not None:
        print(f"MRV solution: {solution}")
    else:
        print("MRV solution: No solution found")
    
    print("=" * 60)
    print("Pipeline completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    pipeline()

