# TINY MACHINE-LEARNING TOOLKIT

It delivers a small package that cleans data, runs tiny ML, and documents itself. Basically a tiny machine learning pipeline.

 Just a mini engine that cleans some messy data, explores/understands it, trains some simple ML models on it, compares results, and eventually clusters the data (K-Means).
 Intro paragraph
 Intro paragraph (Explain what the project does)
1. Bulletpoints
2. Bulletpoints
3. Bulletpoints
4. Bulletpoints
5. Bulletpoints
6. Bulletpoints (Imbed useful keywords)



\\ User Instructions



\\ Contributor Expectations




\\ Files Explanations
- toolkit_demo.py ==>
-Load messy CSV
-Clean it using cleaner.py
-Run tiny regression
-Run tiny k-means
-Compare with sklearn
-Print a tiny summary

cleaner.py ==>

- kmeans.py ==>
–Choose K random points (fake cluster centers)
-Totally random. They're placeholders.
-Assign each data point to the nearest centroid
-Use Euclidean distance (standard distance formula).
-Move each centroid to the average of its assigned group
-Take all points assigned to centroid #1, compute their mean and that becomes the new centroid #1.
-Repeat until:
Assignments no longer change or Centroids barely move

- regression.py ==>
- Implements a tiny linear regression model using gradient descent
- Provides comparison function with sklearn's LinearRegression

\\ Issues (Work in Progress)
* In cleaner.py, for enforce_types(), For float64:
 pd.to_numeric(..., errors="coerce") already gives float64. It’s harmless (so this is not a bug — just noisy)
 For this functino in this file, I'm also working on:
 strip whitespace
 replace empty strings with

* Why do we predict inside fit() AND also have a predict() function?
Because they serve different purposes.
 Inside fit()
You predict only to compute the gradient:
y_pred = X @ weights + bias
error  = y_pred - y
This prediction never leaves fit().
It’s temporary.
It’s used only to update weights and bias.
After you update w and b, you're done with training (one step).
 The predict() function
THIS is the real inference/prediction the model exposes to the outside world.
After training (even one step), you call:
model.predict(new_data)
Why separate? Because fit() is for training and predict() is for using the trained model
Every real ML model (sklearn, TF, PyTorch) separates these two
If fit() returned predictions, you couldn't reuse it later.