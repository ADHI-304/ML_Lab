import numpy as np
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# Dataset
X = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
y = np.array([2, 3, 5, 4, 6, 8, 7, 9, 10, 12])

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y,
                                                    test_size=0.3,
                                                    random_state=42)

# ---------- Polynomial Regression From Scratch (Degree 2) ----------

# Build polynomial features manually: X, X^2
X_train_poly = np.column_stack((np.ones(len(X_train)),    # bias term
                                X_train,
                                X_train**2))

# Normal Equation: θ = (Xᵀ X)⁻¹ Xᵀ y
theta = np.linalg.inv(X_train_poly.T @ X_train_poly) @ (X_train_poly.T @ y_train)

b0, b1, b2 = theta  # coefficients

# Predict full curve for plotting
X_full = np.linspace(X.min(), X.max(), 200)
X_full_poly = np.column_stack((np.ones(len(X_full)),
                               X_full,
                               X_full**2))

y_pred_curve = X_full_poly @ theta

# Plot
plt.scatter(X, y, label="Actual Data")
plt.plot(X_full, y_pred_curve, color="red", label="Polynomial Curve (Degree 2)")
plt.legend()
plt.show()