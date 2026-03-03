import numpy as np
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

X = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]).reshape(-1, 1)
y = np.array([2, 3, 5, 4, 6, 8, 7, 9, 10, 12])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

x_train_flat, y_train_flat = X_train.flatten(), y_train
mean_x, mean_y = np.mean(x_train_flat), np.mean(y_train_flat)

b1 = np.sum((x_train_flat - mean_x) * (y_train_flat - mean_y)) / np.sum((x_train_flat - mean_x) ** 2)
b0 = mean_y - (b1 * mean_x)
y_line = b0 + b1 * X.flatten()

plt.scatter(X, y, label='Actual Data')     
plt.plot(X, y_line, color='red', label='Line') 
plt.legend()                                
plt.show()                                  
 