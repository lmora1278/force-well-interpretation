# Binary neural network

## Scope

`BinaryMLPClassifier` implements a single ReLU hidden layer and one sigmoid
output using NumPy and explicit backpropagation. Registry name: `binary_mlp`.
This milestone verifies mathematics and software behavior on synthetic data.
It does not fit FORCE observations or evaluate reserved wells. Field comparisons
belong in the next joint classification notebook.

## Forward pass and objective

With X shaped (n, d), W1 shaped (d, h), and W2 shaped (h, 1):

```text
Z1 = X W1 + b1
H = max(0, Z1)
z = H W2 + b2
p = sigmoid(z)
L = mean(logaddexp(0, z) - y*z)
```

The output is binary cross-entropy calculated from logits for numerical
stability. Labels are mapped to 0 and 1 using sorted original class order.
Exactly two classes are required. Probabilities are returned in that same order;
the fixed 0.5 threshold selects the second class at a tie.

## Backpropagation

```text
D2 = (p - y) / n
dW2 = H.T D2
db2 = sum(D2, axis=0)
D1 = (D2 W2.T) * (Z1 > 0)
dW1 = X.T D1
db1 = sum(D1, axis=0)
```

All gradients are computed at the same parameter state before any parameter is
updated. ReLU's derivative at zero is defined as zero. Full-batch gradient
descent subtracts learning_rate times each gradient. Row shuffling is therefore
unnecessary for this optimizer; whole-well partition boundaries remain essential.

## Initialization, stopping and limits

Hidden weights use seeded normal draws with standard deviation sqrt(2/d),
output weights use sqrt(1/h), and biases start at zero. Every fit restarts the
seeded initialization. Defaults are 8 hidden units, learning rate 0.05, 2000
updates, tolerance 1e-7 and seed 577. These defaults are not yet selected FORCE
settings. Inputs should be standardized using training data only.

The history includes the initial loss and each post-update loss. Stopping uses
absolute training-loss change; tolerance zero forces the complete update budget.
`converged_` reports this numerical criterion, not optimality or generalization.
There is no validation-based early stopping, regularization, class weighting,
dropout or automatic differentiation. ReLU units may become inactive; the loss
can have local minima, and a high learning rate can cause unstable updates.
Finite-input and numerical checks reject invalid fitting/prediction instead of
silently returning invalid probabilities. Failed refitting clears earlier state.

## Course alignment

Reference: Randy Davila, Lecture 12,
`notebooks/lecture-12-neural-networks-autodiff/01-from-neurons-to-networks.ipynb`,
especially matrix backpropagation, gradient checking and modern output contracts;
and `src/rice_dsm/ml/neural.py` (`DenseLayer`, `ReLU`, `LogisticCrossEntropy`).

Repository: https://github.com/RandyRDavila/Data-Science-Machine-Learning-Fall-2026

Inspected snapshot: `b697d54af35e43f9d5032d01d77fbc291d947aeb`.
The course's initial worked network uses sigmoid/MSE. This implementation uses
the notebook's discussed ReLU extension and binary sigmoid/cross-entropy output
contract. Weight matrices are stored transposed relative to its DenseLayer;
the corresponding matrix products and gradients are transposed consistently.

## Correctness evidence

Tests perturb every weight and bias on a tiny problem and compare central
differences with analytical derivatives, away from ReLU kinks. Additional tests
check a simultaneous one-step update, nonlinear XOR learning, deterministic
refitting, extreme-logit stability, class/shape/fitted-state contracts, invalid
controls and stopping behavior. A trusted MLP receives identical weights to
independently compare forward predictions; optimizer trajectories are not
claimed identical. Passing these tests is not evidence of FORCE performance.

## Next applied investigation

Compare logistic regression, Gini tree, KNN and this network on identical,
bounded development samples using training-only scaling, whole-well boundaries,
balanced accuracy, precision/recall, average precision and per-well diagnostics.
Explain training curves and failure modes without presenting uncalibrated
probabilities as confidence. Keep the 20 reserved wells closed until the revised
expanded evaluation protocol is committed.
