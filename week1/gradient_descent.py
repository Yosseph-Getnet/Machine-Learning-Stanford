import numpy as np
import matplotlib.pyplot as plt

# Training data
x_train = np.array([1.0, 2.0])   # Size (1000 sqft)
y_train = np.array([300.0, 500.0]) # Price (1000s of dollars)

# Function to calculate the gradient
def compute_gradient(x, y, w, b): 
    m = x.shape[0]    
    dj_dw = 0
    dj_db = 0
    
    for i in range(m):  
        f_wb = w * x[i] + b 
        dj_dw_i = (f_wb - y[i]) * x[i] 
        dj_db_i = f_wb - y[i] 
        dj_db += dj_db_i
        dj_dw += dj_dw_i 
    dj_dw = dj_dw / m 
    dj_db = dj_db / m 
        
    return dj_dw, dj_db

# Gradient Descent Algorithm
def gradient_descent(x, y, w_in, b_in, alpha, num_iters): 
    w = w_in
    b = b_in
    
    for i in range(num_iters):
        # Calculate gradients
        dj_dw, dj_db = compute_gradient(x, y, w, b)     

        w = w - alpha * dj_dw                            
        b = b - alpha * dj_db                            
        
    return w, b

# Running Gradient Descent
initial_w = 0
initial_b = 0
iterations = 10000
tmp_alpha = 1.0e-2

w_final, b_final = gradient_descent(x_train ,y_train, initial_w, initial_b, tmp_alpha, iterations)
print(f"Final parameters: w = {w_final:0.2f}, b = {b_final:0.2f}")

# Plotting the result
plt.scatter(x_train, y_train, marker='x', c='r', label="Actual Data")
plt.plot(x_train, w_final*x_train + b_final, label="Gradient Descent Fit")
plt.title("Housing Prices: Gradient Descent Result")
plt.legend()
plt.show()