import numpy as np
import matplotlib.pyplot as plt

x_train = np.array([1.0, 2.0, 3.0])
y_train = np.array([300.0, 500.0, 700.0])

# b is kept at a constant value 0
b = 0
# Testing different values of w to see how the cost J(w) changes
w_values = np.array([0, 100, 200, 300, 400])
costs = []

for w in w_values:
   
    m = x_train.shape[0]
    f_wb = w * x_train
    cost = (1/(2*m)) * np.sum((f_wb - y_train)**2)
    costs.append(cost)

# Plotting J(w) - The Cost Function Parabola
plt.plot(w_values, costs, marker='o', c='orange')
plt.title("Cost Function Intuition: J(w) vs w")
plt.xlabel("w (Weight)")
plt.ylabel("J (Cost)")
plt.grid()
plt.show()