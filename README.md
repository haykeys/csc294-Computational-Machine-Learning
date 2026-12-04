# CSC294 — Computational Machine Learning Portfolio

## Tech Stack

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C)
![seaborn](https://img.shields.io/badge/seaborn-4C72B0)
![pytest](https://img.shields.io/badge/pytest-0A9EDC?logo=pytest&logoColor=white)

## Topics

| # | Topic | Notes | Implementation |
|---|-------|-------|----------------|
| 01 | k-means | [notes](topics/k-means/notes.md) | In notes: cold (partial) & sklearn |
| 02 | PCA | [notes](topics/PCA/notes.md) | In notes: sklearn |
| 03 | SVD | [notes](topics/SVD/notes.md) | In notes: NumPy |
| 04 | kNN | [notes](topics/kNN/notes.md) | In notes: sklearn |
| 05 | Linear Regression | [notes](topics/linear-regression/notes.md) | [cold, via gradient descent](topics/gradient-descent/implementation.py); in notes: sklearn |
| 06 | Gradient Descent | [notes](topics/gradient-descent/notes.md) | [cold](topics/gradient-descent/implementation.py) |
| 07 | Training, Testing & Cross-Validation | [notes](topics/train-and-test/cross-validation.md) | In notes: cold (partial) |
| 08 | SVM | [notes](topics/SVM/notes.md) | In notes: sklearn |
| 09 | Decision Trees & Random Forest | [notes](topics/trees/decision-trees) | — |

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
