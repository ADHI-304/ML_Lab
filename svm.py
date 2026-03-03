import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

iris = load_iris()
X = iris.data[:100, :2]
y = np.where(iris.target[:100] == 0, -1, 1)

X = (X - X.mean(axis=0)) / X.std(axis=0)

w = np.zeros(2)
b = 0
lr = 0.01
C = 1

for _ in range(2000):
    for xi, yi in zip(X, y):
        if yi * (np.dot(w, xi) + b) < 1:
            w -= lr * (w - C * yi * xi)
            b += lr * C * yi
        else:
            w -= lr * w

xx = np.linspace(X[:,0].min(), X[:,0].max(), 100)
yy = -(w[0] * xx + b) / w[1]

plt.scatter(X[:,0], X[:,1], c=y, cmap="viridis", edgecolors='k')
plt.plot(xx, yy, 'k', linewidth=2)
plt.title("Correct SVM Decision Boundary")
plt.show()
