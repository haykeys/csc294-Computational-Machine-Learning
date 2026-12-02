# CSC294 — Computational Machine Learning Portfolio

## Topics

| # | Topic | Notes | From scratch | Library |
|---|-------|-------|--------------|---------|
| 01 | k-means | [notes](topics/k-means/notes.md) | [step snippets](topics/k-means/notes.md#steps) (partial) | [sklearn](topics/k-means/notes.md#implementing-with-sklearn) |
| 02 | PCA | [notes](topics/PCA/notes.md) | — | [sklearn](topics/PCA/notes.md#sklearn-implementation) |
| 03 | SVD | [notes](topics/SVD/notes.md) | — | [NumPy](topics/SVD/notes.md#implementation) |
| 04 | kNN | [notes](topics/kNN/notes.md) | — | [sklearn](topics/kNN/notes.md#steps-with-sklearn-implementation) |
| 05 | Linear Regression | [notes](topics/linear-regression/notes.md) | [via gradient descent](topics/gradient-descent/implementation.py) | [sklearn](topics/linear-regression/notes.md#sklearn-implementation-training) |
| 06 | Gradient Descent | [notes](topics/gradient-descent/notes.md) | [my implementation](topics/gradient-descent/implementation.py) | — |
| 07 | Training, Testing & Cross-Validation | [notes](topics/train-and-test/cross-validation.md) | [LOOCV split](topics/train-and-test/cross-validation.md#leave-one-out-cross-validation-loocv) (partial) | — |
| 08 | SVM | [notes](topics/SVM/notes.md) | — | [sklearn](topics/SVM/notes.md#implementation) |
| 09 | Decision Trees & Random Forest | [notes](topics/trees/decision-trees) | — | — |

## Import Block

```python
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns
```

## Summary Table

<table>
<thead>
<tr>
<th>Method/Algorithm</th>
    <th>Type</th>
    <th>Inputs</th>
    <th>Numbers set/involved</th>
</tr>
</thead>
<tbody>
    
<tr>
<th>kNN</th>
    <td>supervised</td>
    <td>$k$ (number of labeled neighbors consulted)</td>
    <td>labels for the rest of the data </td>
</tr>

<tr>
<th>k-means</th>
    <td>unsupervised</td>
    <td>$k$ (number of clusters), unlabeled data</td>
    <td>cluster assignment for each point and the $k$ centroids, chosen to minimize WCSS</td>
</tr>
<tr>
<th>PCA</th>
    <td>unsupervised</td>
    <td>number of components to keep (or a target % of variance explained), centered data</td>
    <td>principal component directions, variance explained by each component, and each point's scores (coordinates along the components)</td>
</tr>
<tr>
<th>SVD</th>
    <td>unsupervised</td>
    <td>data matrix $X$ ($n \times d$); optionally a rank $r$ for truncated SVD</td>
    <td>$X = U \Sigma V^\top$: singular values (diagonal of $\Sigma$), left singular vectors $U$, right singular vectors $V$</td>
</tr>
<tr>
<th>Spectral Clustering</th>
    <td>unsupervised</td>
    <td> </td>
    <td> </td>
</tr>
<tr>
<th>Regression</th>
    <td>Supervised</td>
    <td> </td>
    <td> </td>
</tr>
</tbody>
</table>
