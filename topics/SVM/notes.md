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

- Goal of SVM is to find the decision boundary that maximizes the margin subject to the penalty term
