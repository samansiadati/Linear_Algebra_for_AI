# %% [markdown]
# # Linear Algebra for AI: Chapter 5, Determinants and Inverses
# ## Code Lab
# 
# Companion code for Chapter 5. Requires Python 3.10+ and NumPy.
# Type the examples yourself, change them, and try to predict each output before you run the code.

# %%
import numpy as np

# %% [markdown]
# ## Lab 1: Determinants

# %%
A = np.array([[3.0, 1.0], [1.0, 2.0]])
print(round(float(np.linalg.det(A)), 6))                  # 5.0

def det_elim(A):
    """Determinant as (-1)^swaps times the product of the pivots."""
    U = np.array(A, dtype=float)
    n, sign = len(U), 1.0
    for k in range(n):
        p = k + np.argmax(np.abs(U[k:, k]))
        if U[p, k] == 0:
            return 0.0
        if p != k:
            U[[k, p]] = U[[p, k]]
            sign = -sign
        U[k + 1:, k:] -= np.outer(U[k + 1:, k] / U[k, k], U[k, k:])
    return float(sign * np.prod(np.diag(U)))

B = np.array([[1, 1, 1], [2, 1, -1], [1, -1, 2]], dtype=float)
print(round(det_elim(B), 6), round(float(np.linalg.det(B)), 6))   # -7.0 -7.0

rng = np.random.default_rng(0)
P, Q = rng.standard_normal((4, 4)), rng.standard_normal((4, 4))
d = np.linalg.det
print(np.isclose(d(P @ Q), d(P) * d(Q)))                  # True
print(np.isclose(d(P.T), d(P)))                           # True
print(np.isclose(d(2 * P), 2**4 * d(P)))                  # True
print(np.isclose(d(P + Q), d(P) + d(Q)))                  # False

# %% [markdown]
# For large matrices the determinant underflows or overflows, so use the logarithm.

# %%
C = 0.1 * np.eye(400)
print(np.linalg.det(C))                                   # 0.0   (underflow)
sign, logdet = np.linalg.slogdet(C)
print(sign, round(float(logdet), 3))                      # 1.0 -921.034

# %% [markdown]
# ## Lab 2: Inverses by Gauss-Jordan

# %%
def inverse_gj(A):
    """Invert A by reducing (A | I) to (I | A^-1), with partial pivoting."""
    n = len(A)
    M = np.column_stack([np.array(A, dtype=float), np.eye(n)])
    for k in range(n):
        p = k + np.argmax(np.abs(M[k:, k]))
        if abs(M[p, k]) < 1e-12:
            raise ValueError("matrix is singular (to working precision)")
        M[[k, p]] = M[[p, k]]
        M[k] /= M[k, k]
        for i in range(n):
            if i != k:
                M[i] -= M[i, k] * M[k]
    return M[:, n:]

A = np.array([[2, 1, 0], [1, 2, 1], [0, 1, 2]], dtype=float)
Ainv = inverse_gj(A)
print(np.round(4 * Ainv, 6))
# [[ 3. -2.  1.]
#  [-2.  4. -2.]
#  [ 1. -2.  3.]]
print(np.allclose(A @ Ainv, np.eye(3)))                   # True

# %% [markdown]
# Solving is better than inverting. The exact residuals depend on your machine.

# %%
rng = np.random.default_rng(1)
n = 500
U, _ = np.linalg.qr(rng.standard_normal((n, n)))
V, _ = np.linalg.qr(rng.standard_normal((n, n)))
A = U @ np.diag(np.logspace(0, -10, n)) @ V.T             # condition number 1e10
b = A @ np.ones(n)

x_solve = np.linalg.solve(A, b)
x_inv = np.linalg.inv(A) @ b
res = lambda x: np.linalg.norm(A @ x - b)
print(res(x_solve) < res(x_inv))                          # True
print(f"{res(x_solve):.0e}  {res(x_inv):.0e}")            # solve is far smaller

# %% [markdown]
# ## Lab 3: Conditioning

# %%
A = np.array([[1.0, 1.0], [1.0, 1.0001]])
print(f"{np.linalg.cond(A):.0f}")                         # 40002

b, db = np.array([2.0, 2.0001]), np.array([0.0, 0.0001])
x = np.linalg.solve(A, b)
dx = np.linalg.solve(A, b + db) - x
rel = np.linalg.norm
amplification = (rel(dx) / rel(x)) / (rel(db) / rel(b))
print(f"{amplification:.0f}")                             # 28285

# the determinant says nothing about conditioning
S = 0.1 * np.eye(100)
T = np.diag([1e5, 1e-5])
for M in (S, T):
    print(f"det = {np.linalg.det(M):.0e}   cond = {np.linalg.cond(M):.0e}")
# det = 1e-100   cond = 1e+00
# det = 1e+00   cond = 1e+10

# %% [markdown]
# The Hilbert matrix is a classical badly conditioned example.

# %%
for n in (4, 8, 12):
    i = np.arange(n)
    H = 1.0 / (i[:, None] + i[None, :] + 1)
    x_true = np.ones(n)
    x = np.linalg.solve(H, H @ x_true)
    print(n, f"cond = {np.linalg.cond(H):.1e}", f"error = {np.abs(x - x_true).max():.0e}")

# %% [markdown]
# Features on very different scales make a matrix badly conditioned.

# %%
rng = np.random.default_rng(2)
income = rng.normal(50_000, 10_000, 200)
rate = rng.normal(0.05, 0.01, 200)
X = np.column_stack([income, rate])
Z = (X - X.mean(axis=0)) / X.std(axis=0)
print(f"raw: {np.linalg.cond(X):.0e}   standardized: {np.linalg.cond(Z):.2f}")

# %% [markdown]
# ## Lab 4: Determinants and inverses in AI
# A Gaussian density computed without an explicit inverse.

# %%
def gaussian_logpdf(x, mu, Sigma):
    diff = x - mu
    sign, logdet = np.linalg.slogdet(Sigma)
    maha = diff @ np.linalg.solve(Sigma, diff)
    return -0.5 * (len(x) * np.log(2 * np.pi) + logdet + maha)

Sigma = np.array([[4.0, 2.0], [2.0, 3.0]])
print(round(float(np.exp(gaussian_logpdf(np.array([2.0, 1.0]),
                                         np.zeros(2), Sigma))), 6))   # 0.034129

# %% [markdown]
# Ridge regression on two perfectly redundant features.

# %%
X = np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]); y = np.array([2.0, 4.0, 6.0])
G = X.T @ X
print(np.linalg.matrix_rank(G))                           # 1 : singular
for lam in (0.001, 0.1, 10.0):
    M = G + lam * np.eye(2)
    w = np.linalg.solve(M, X.T @ y)
    print(lam, np.round(w, 4), f"cond = {np.linalg.cond(M):.1f}")
# 0.001 [1. 1.] cond = 28001.0
# 0.1 [0.9964 0.9964] cond = 281.0
# 10.0 [0.7368 0.7368] cond = 3.8

# %% [markdown]
# The Sherman-Morrison update, checked against a fresh inverse.

# %%
def sherman_morrison(Ainv, u, v):
    Au, vA = Ainv @ u, v @ Ainv
    return Ainv - np.outer(Au, vA) / (1.0 + v @ Au)

rng = np.random.default_rng(3)
A = rng.standard_normal((5, 5)) + 5 * np.eye(5)
u, v = rng.standard_normal(5), rng.standard_normal(5)
fast = sherman_morrison(np.linalg.inv(A), u, v)
print(np.allclose(fast, np.linalg.inv(A + np.outer(u, v))))       # True
