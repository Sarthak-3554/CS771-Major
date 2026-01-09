import numpy as np
import sklearn
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics.pairwise import polynomial_kernel
from sklearn.linear_model import LinearRegression, Ridge
import sys

# You are allowed to import any submodules of sklearn e.g. metrics.pairwise to construct kernel Gram matrices
# You are not allowed to use other libraries such as scipy, keras, tensorflow etc

# SUBMIT YOUR CODE AS A SINGLE PYTHON (.PY) FILE INSIDE A ZIP ARCHIVE
# THE NAME OF THE PYTHON FILE MUST BE submit.py

# DO NOT CHANGE THE NAME OF THE METHODS my_kernel, my_decode etc BELOW
# THESE WILL BE INVOKED BY THE EVALUATION SCRIPT. CHANGING THESE NAMES WILL CAUSE EVALUATION FAILURE

# You may define any new functions, variables, classes here

################################
# Non Editable Region Starting #
################################
def my_kernel( X1, Z1, X2, Z2 ):
################################
#  Non Editable Region Ending  #
################################

    # Use this method to compute Gram matrices for your proposed kernel
    # Your kernel matrix will be used to train a kernel ridge regressor
    Kz = polynomial_kernel(Z1,Z2, degree=5, coef0=-1.0)
    Kx = X1 @ X2.T
    G = Kx * Kz + 1.0
    return G
def read_data(file_path):
    n_train = 4000
    n_test = 1000
    x_train = np.loadtxt( "secret_x_trn.txt" ).reshape( ( n_train, 1 ) )
    x_test = np.loadtxt( "secret_x_tst.txt" ).reshape( ( n_test, 1 ) )
    Z_train = np.loadtxt( "secret_Z_trn.txt" )
    Z_test = np.loadtxt( "secret_Z_tst.txt" )
    y_train = np.loadtxt( "secret_y_trn.txt" ).reshape( ( n_train, 1 ) )
    y_test = np.loadtxt( "secret_y_tst.txt" ).reshape( ( n_test, 1 ) )


def calculate_A(k):
    rows = k
    cols = 4 * (k -1 )
    A = np.zeros((rows, cols), dtype=float)

    A[0, 0] = 0.5
    A[0, 1] = -0.5
    A[0, 2] = 0.5
    A[0, 3] = -0.5
    
    for i in range(1, k-1):
        row=i
        col=4*(i-1)
        A[row, col + 0] = 0.5
        A[row, col + 1] = -0.5
        A[row, col + 2] = -0.5
        A[row, col + 3] = 0.5
        A[row, col + 4] = 0.5
        A[row, col + 5] = -0.5
        A[row, col + 6] = 0.5
        A[row, col + 7] = -0.5

    A[32,124] = 0.5
    A[32,125] = -0.5
    A[32,126] = -0.5
    A[32,127] = 0.5

    return A

def calculate_delays(x,a,b,c,d):
    
    # to ensure non-negativity of delays
    eps_ab = 0
    eta_cd = 0

    for i in range(32):
        base = 4*i
        a[i] = x[base]
        b[i] = x[base+1]
        eps_ab = min(eps_ab, a[i], b[i])
        c[i] = x[base+2]
        d[i] = x[base+3]
        eta_cd = min(eta_cd, c[i], d[i])

    if (eps_ab<0):
        eps_ab = -eps_ab

    if (eta_cd<0):
        eta_cd = -eta_cd

    for i in range(32):
        a[i] = a[i] + eps_ab
        b[i] = b[i] + eps_ab
        c[i] = c[i] + eta_cd
        d[i] = d[i] + eta_cd

    return a,b,c,d

def de_kron(w):

    k = int(np.sqrt(len(w)))   # k = 33
    # u = np.zeros(k)
    # v= np.zeros(k)
    # u[0]=1.0
    # v = w[0:k].astype(float)
    # # # reshape w into k x k matrix
    # w = w.reshape(k, k)
    # u = (w @ v.T)/np.dot(v, v)
    # w=w.flatten()
    # return u, v
    w = w.reshape(k, k)

    # choose pivot row r (row with max norm is robust)
    row_norms = np.linalg.norm(w, axis=1)
    r = int(np.argmax(row_norms))
    v_tilde = w[r, :].astype(float)

    # choose pivot column j (largest magnitude in v_tilde)
    j = int(np.argmax(np.abs(v_tilde)))
    if np.isclose(v_tilde[j], 0.0):
        raise ValueError("Pivot element is zero; cannot de-Kronecker with this strategy.")

    v = v_tilde.copy()       
    u = w[:, j] / v[j]         

    # normalize so u[r] == 1 exactly (numerical safeguard)
    if not np.isclose(u[r], 1.0):
        scale = u[r]
        if np.isclose(scale, 0.0):
            scale = np.max(np.abs(u))
        if scale != 0.0:
            u = u / scale
            v = v * scale
    w=w.flatten()
    return u, v
    
################################
# Non Editable Region Starting #
################################
def my_decode( w ):
################################
#  Non Editable Region Ending  #
################################

    # Use this method to invert a PUF linear model to get back delays
    # w is a single 1089-dim vector (last dimension being the bias term)
    # The output should be eight 32-dimensional vectors

    u,v = de_kron(w)

    A = calculate_A(33)

    U, s, VT = np.linalg.svd(A, full_matrices=False)
    s_inv = np.array([1/si if si > 0 else 0.0 for si in s])
    A_plus = VT.T @ np.diag(s_inv) @ U.T
    x1_solution = A_plus @ u
    x2_solution = A_plus @ v

    # reg = Ridge(alpha=1e-8, fit_intercept=False, positive=True)
    # reg.fit(A, u)
    # x1_solution = reg.coef_.ravel()
    
    # reg = Ridge(alpha=1e-8, fit_intercept=False, positive=True)
    # reg.fit(A, v)
    # x2_solution = reg.coef_.ravel()

    # reg = LinearRegression(fit_intercept=False, positive=True)
    # reg.fit(A, u)
    # x1_solution = reg.coef_.ravel()

    # reg = LinearRegression(fit_intercept=False, positive=True)
    # reg.fit(A, v)
    # x2_solution = reg.coef_.ravel()

    a = np.zeros(32)
    b = np.zeros(32)
    c = np.zeros(32)
    d = np.zeros(32)
    p = np.zeros(32)
    q = np.zeros(32)
    r = np.zeros(32)
    s = np.zeros(32)

    a,b,c,d = calculate_delays(x1_solution, a, b, c, d)
    p,q,r,s = calculate_delays(x2_solution, p, q, r, s)

    return a, b, c, d, p, q, r, s