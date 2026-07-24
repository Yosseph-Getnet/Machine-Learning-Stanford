import numpy as np

# Training data from the lab
x_train = np.array([1.0, 2.0])
y_train = np.array([300.0, 500.0])

def compute_cost(x, y, w, b): 
    """
    Computes the cost function for linear regression.
    Args:
      x (ndarray): Data, m examples 
      y (ndarray): target values
      w,b (scalar): model parameters  
    Returns
        total_cost (float): The cost of using w,b as the parameters for linear regression
               to fit the data points in x and y
    """
    m = x.shape[0] 
    cost_sum = 0 
    for i in range(m): 
        f_wb = w * x[i] + b   
        cost = (f_wb - y[i]) ** 2  
        cost_sum = cost_sum + cost  
    total_cost = (1 / (2 * m)) * cost_sum  

    return total_cost

w = 200
b = 100
print(f"Cost at w=200, b=100: {compute_cost(x_train, y_train, w, b)}")
print(f"Cost at w=100, b=100: {compute_cost(x_train, y_train, 100, 100)}")