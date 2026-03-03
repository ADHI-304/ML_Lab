import pandas as pd
import numpy as np

# Load dataset
pima = pd.read_csv(r"C:\ML_lab\diabetes.csv")

# Feature columns
feature_cols = [
    'Pregnancies',
    'Insulin',
    'BMI',
    'Age',
    'Glucose',
    'BloodPressure',
    'DiabetesPedigreeFunction'
]

X = pima[feature_cols].values
y = pima['Outcome'].values


# --------------------------
# DECISION TREE FROM SCRATCH
# --------------------------

# Gini Impurity
def gini(y):
    classes = np.unique(y)
    impurity = 1
    for c in classes:
        p = np.sum(y == c) / len(y)
        impurity -= p ** 2
    return impurity


# Split dataset
def split_dataset(X, y, feature_index, threshold):
    left_mask = X[:, feature_index] <= threshold
    right_mask = X[:, feature_index] > threshold
    return X[left_mask], X[right_mask], y[left_mask], y[right_mask]


# Find best split
def best_split(X, y):
    best_feature = None
    best_threshold = None
    best_gini = 999

    n_samples, n_features = X.shape

    for feature in range(n_features):
        thresholds = np.unique(X[:, feature])

        for t in thresholds:
            X_left, X_right, y_left, y_right = split_dataset(X, y, feature, t)

            if len(y_left) == 0 or len(y_right) == 0:
                continue

            g = (len(y_left) / len(y)) * gini(y_left) + \
                (len(y_right) / len(y)) * gini(y_right)

            if g < best_gini:
                best_feature = feature
                best_threshold = t
                best_gini = g

    return best_feature, best_threshold


# Tree node structure
class Node:
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value  # leaf class


# Build tree recursively
def build_tree(X, y, depth=0, max_depth=5):
    if len(np.unique(y)) == 1 or depth == max_depth:
        leaf_class = np.bincount(y).argmax()
        return Node(value=leaf_class)

    feature, threshold = best_split(X, y)
    if feature is None:
        leaf_class = np.bincount(y).argmax()
        return Node(value=leaf_class)

    X_left, X_right, y_left, y_right = split_dataset(X, y, feature, threshold)

    left_child = build_tree(X_left, y_left, depth + 1, max_depth)
    right_child = build_tree(X_right, y_right, depth + 1, max_depth)

    return Node(feature, threshold, left_child, right_child)


# Prediction function
def predict_single(node, sample):
    if node.value is not None:
        return node.value

    if sample[node.feature] <= node.threshold:
        return predict_single(node.left, sample)
    else:
        return predict_single(node.right, sample)


def predict(tree, X_test):
    predictions = []
    for sample in X_test:
        predictions.append(predict_single(tree, sample))
    return np.array(predictions)


# Train the tree
tree_model = build_tree(X, y, max_depth=5)

# Make predictions
y_pred = predict(tree_model, X)

# Accuracy
accuracy = np.sum(y_pred == y) / len(y)
print("Accuracy:", accuracy)


# ---------------------------------
# SIMPLE TEXT-BASED TREE VISUALIZER
# ---------------------------------

def visualize_tree(node, depth=0, prefix=""):
    indent = "│   " * (depth - 1) + ("├── " if depth > 0 else "")

    if node.value is not None:
        print(f"{indent}Leaf → Class {node.value}")
        return

    feature_name = feature_cols[node.feature]
    print(f"{indent}{feature_name} <= {node.threshold}")

    # Left child
    visualize_tree(node.left, depth + 1, "L")

    # Right child
    indent = "│   " * (depth - 1) + ("└── " if depth > 0 else "")
    print(f"{indent}{feature_name} > {node.threshold}")

    visualize_tree(node.right, depth + 1, "R")

print("\nDecision Tree Visualization:\n")
visualize_tree(tree_model)
