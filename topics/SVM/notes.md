## SVM (Support Vector Machines)

- binary classification method (= supervised)
- $MSE_{classification}$ = $\frac{|wrong|}{total}$
    - we want the smallest possible value
- how to quantify distance between two different items when there is no notion of distance?
    - use indicator functions:
        - 1 if true class $\neq$ predicted class
        - 0 if true $=$ predicted

### Maximal Margin Classifier

- line separating data, with margins; we want a line that has the largest margin (= Maximal Margin)
- points in the margin = violations to the margin
- only works with linearly separated data
- doesn't allow violations to the margin with the largest margin possible

### SVM = relaxation to the maximal margin

- We want to balance:
    - widest margin
    - allowing (but limiting) violations to the boundary (how?)
- Relaxation = "I can't get what I want computationally, so we resort to whatever is closest"

- Slack variables: any points within the boundary (in margin)
    - denoted as $\xi_i$
    - accumulate penalties/costs
    - data point on wrong side of boundary = $\xi_i$ > 0
    - right side of the boundary but violating margin = 0 < $\xi_i$ < 1
    - no penalty:
        - data point exactly on the margin
        - on right side of line & not on the margin

- Cost of slack variables = $\Sigma$ $\xi_i$
    - control with parameter $C > 0$
    - penalty term = $C$ $\Sigma$ $\xi_i$

- We balance the two:
    1. having the biggest possible margin
    2. limit costs of the slack variables

- **Goal of SVM is to find the decision boundary that maximizes the margin subject to the penalty term**

## Kernel Method

- SVM assumes that data is linearly separated, meaning that it can only lay down linear decision boundaries
    - We can use kernel trick on circular data (*RBF - Radial Basis Space*)

- We are trying to get past the limitation of SVM by performing the equivalent of: projecting the data to a higher dimension (to allow a clean cut/split of data) and pushing it back down
    - decision boundary = sheet in 3D

- Textbook definition: Deal with linearly inseparable data by creating nonlinear combinations of original features to project them onto a higher dimensional space, then train a linear SVM model to classify data in new feature space

### Implementation
SVM in `sklearn`
```python
# Separate our data into inputs and class labels
inputs = new_data_np[:,:2]
classes = new_data_np[:,2]

# Create the details of the model
# Note that C is very large here! -> high cost = absolutely no violations allowed
first_SVM = SVC(kernel="linear", C=1E10)

# Fit the model to our data
first_SVM.fit(inputs, classes)

plt.scatter(inputs[:, 0], inputs[:, 1], c=classes, s=50, cmap='autumn')
plot_svc_decision_function(first_SVM, plot_support=True) # visualize decision boundary with its margins
```


Kernel Trick
```python
clf = SVC(kernel='rbf', C=1E6)
clf.fit(circ_data, circ_class) # circ_data & circ_class intentionally created to be circular data

plt.scatter(circ_data[:, 0], circ_data[:, 1], c=circ_class, s=50, cmap='autumn')
plot_svc_decision_function(clf, plot_support=True)
```