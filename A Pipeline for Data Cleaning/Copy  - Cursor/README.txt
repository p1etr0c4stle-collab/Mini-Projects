Pipeline --> A sequence of steps your data flows through, in order.
1. Input: messy CSVs
2. Process: clean + sanitize
3. Output: usable numerical arrays
4. Analysis: run K-means + linear regression
5. Diagnostics: run CSP checks (AC-3 + MRV)
6. Report: print a summary


Sanitized arrays --> clean the data, convert to proper numeric arrays, save them somewhere.

K-means and Linear Regression are proofs that the cleaned data is usable.
K-means:
* Input: sanitized numeric array
* Output: cluster labels
Just confirms your data is numeric and structured

Linear Regression (from scratch): Used to show you can run a basic prediction model.
 Also proves that the pipeline can pass sanitized data into a math model without errors.


Sanity chekcs --> Run a tiny CSP example using AC-3 + MRV heuristic to show that the constraint-solving code works


The pseudocode:
pipeline():
    # 1. CLEANING for cleaner.py
    df = read_csv(path)
    df_clean = clean_data(df)
    X, y = to_arrays(df_clean)
    save_arrays(X, y)

    # 2. K-MEANS for k-means.py
    clusters = kmeans(X, k=3)
    
    # 3. LINEAR REGRESSION (FROM SCRATCH) for linreg.py
    model = LinearRegressionScratch()
    model.fit(X, y)
    preds = model.predict(X)
    mse = compute_mse(preds, y)

    # 4. CSP CHECKS for csp_ac3.py
    csp = load_demo_csp()
    domains_after_ac3 = ac3(csp)
    solution = backtracking_with_mrv(csp)

    # 5. REPORT placed in pipeline.py
    print("Sanity report:")
    print("Cleaned shape:", X.shape)
    print("K-means clusters:", clusters)
    print("Linear regression MSE:", mse)
    print("AC-3 domains:", domains_after_ac3)
    print("MRV solution:", solution)


Cleaner does not use CSP.
K-means does not use CSP.
linreg does not use CSP.


Purpose for each file:
pipeline.py ==> 
Run cleaner
Run kmeans
Run linreg
Run CSP demo
Print a small summary report (“sanity report”)

cleaner.py ==>
Actually clean real CSV data
Fix types, strip whitespace, remove NaNs, normalize, etc.
Convert cleaned data to NumPy arrays
Save them (or return them)

csp_ac3.py ==>
Demonstrate AC-3 arc consistency
Demonstrate MRV variable ordering
Solve a toy constraint satisfaction problem

linreg.py ==>
Implement gradient descent or normal equation manually
Fit a simple model using the cleaned data
Output predictions + MSE

k-means.py ==>
Implement K-means from scratch
Take the cleaned numeric array and cluster it
Output cluster labels, maybe centroids