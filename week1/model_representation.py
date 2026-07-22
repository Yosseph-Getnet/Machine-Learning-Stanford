import numpy as np
import matplotlib.pyplot as plt

# x_train is the input variable/feature (size in 1000 square feet)
# y_train is the output variable/target (price in 1000s of dollars)
x_train = np.array([1.0, 2.0])
y_train = np.array([300.0, 500.0])

print(f"x_train = {x_train}")
print(f"y_train = {y_train}")

# m is the number of training examples in the training set
m = len(x_train)
print(f"Number of training examples is: {m}")

# Setting the parameters (Weight and Bias)
w = 200
b = 100

def compute_model_output(x, w, b):
    """
    Computes the prediction of a linear model
    Args:
      x (ndarray): Data, m examples 
      w,b (scalar): model parameters  
    Returns
      y (ndarray): model prediction
    """
    m = x.shape[0]
    f_wb = np.zeros(m)
    for i in range(m):
        f_wb[i] = w * x[i] + b
        
    return f_wb

# Prediction calculation
tmp_f_wb = compute_model_output(x_train, w, b)

# Plot model prediction
plt.plot(x_train, tmp_f_wb, c='b',label='Our Prediction')

# Plot the real data points
plt.scatter(x_train, y_train, marker='x', c='r',label='Actual Values')

# Setting the title and labels
plt.title("Housing Prices Prediction")
plt.ylabel('Price (in 1000s of dollars)')
plt.xlabel('Size (1000 sqft)')
plt.legend()
plt.show()