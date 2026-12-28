# %% [markdown]
# # Linear Algebra for AI: Chapter 7, Orthogonality and Projections
# ## Code Lab
# 
# Companion code for Chapter 7. Requires Python 3.10+ and NumPy.
# Type the examples yourself, change them, and try to predict each output before you run the code.

# %%
import numpy as np

# %% [markdown]
# ## Lab 1: Projections

# %%
a = np.array([2.0, 1.0]); b = np.array([3.0, 4.0])
p = (a @ b) / (a @ a) * a
e = b - p
print(p, e, float(a @ e))                       # [4. 2.] [-1.  2.] 0.0

A = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]]); b = np.array([6.0, 0.0, 0.0])
x_hat = np.linalg.solve(A.T @ A, A.T @ b)
print(np.round(x_hat, 6), np.round(A @ x_hat, 6))          # [ 5. -3.] [ 5.  2. -1.]

P = A @ np.linalg.solve(A.T @ A, A.T)
print(np.round(6 * P, 6))
print(np.allclose(P @ P, P), np.allclose(P.T, P))          # True True
print(np.linalg.matrix_rank(P))                            # 2

# %% [markdown]
# ## Lab 2: Gram-Schmidt and QR

# %%
def gram_schmidt(A, modified=True):
    """Return Q, R with A = QR. The columns of A must be independent."""
    A = np.asarray(A, dtype=float)
    m, n = A.shape
    Q, R = np.zeros((m, n)), np.zeros((n, n))
    for k in range(n):
        v = A[:, k].copy()
        for i in range(k):
            R[i, k] = Q[:, i] @ (v if modified else A[:, k])
            v -= R[i, k] * Q[:, i]
        R[k, k] = np.linalg.norm(v)
        Q[:, k] = v / R[k, k]
    return Q, R

A = np.array([[1, 1, 0], [1, 0, 1], [0, 1, 1]], dtype=float)
Q, R = gram_schmidt(A)
print(np.round(Q, 4))
print(np.round(R, 4))
print(np.allclose(Q @ R, A), np.allclose(Q.T @ Q, np.eye(3)))        # True True

# %% [markdown]
# A matrix whose columns are nearly parallel.

# %%
eps = 1e-8
L = np.array([[1, 1, 1], [eps, 0, 0], [0, eps, 0], [0, 0, eps]])
for name, Qm in (("classical", gram_schmidt(L, modified=False)[0]),
                 ("modified",  gram_schmidt(L)[0]),
                 ("numpy qr",  np.linalg.qr(L)[0])):
    print(f"{name:10s} {np.abs(Qm.T @ Qm - np.eye(3)).max():.0e}")

# %% [markdown]
# ## Lab 3: Orthogonal matrices and complements

# %%
t = np.radians(30)
Rot = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
x = np.array([3.0, 4.0])
print(round(float(np.linalg.norm(Rot @ x)), 6))             # 5.0
print(round(float(np.linalg.det(Rot)), 6))                  # 1.0

v = np.array([-2.0, 4.0])
H = np.eye(2) - 2 * np.outer(v, v) / (v @ v)
print(np.round(H @ x, 6) + 0.0, round(float(np.linalg.det(H)), 6))     # [5. 0.] -1.0

# row space and null space are orthogonal
M = np.array([[1.0, 2.0, 1.0], [2.0, 4.0, 3.0]])
n_vec = np.array([-2.0, 1.0, 0.0])
print(M @ n_vec)                                            # [0. 0.]

# %% [markdown]
# ## Lab 4: Projections in AI

# %%
rng = np.random.default_rng(0)
X = np.column_stack([np.ones(50), rng.standard_normal((50, 2))])
y = X @ np.array([1.0, 2.0, -1.0]) + rng.standard_normal(50)
Q, R = np.linalg.qr(X)
w = np.linalg.solve(R, Q.T @ y)
res = y - X @ w
print(np.allclose(w, np.linalg.lstsq(X, y, rcond=None)[0]))     # True
print(np.allclose(X.T @ res, 0))                                # True

# remove a direction from a set of embeddings
E = rng.standard_normal((5, 4))
u = rng.standard_normal(4); u /= np.linalg.norm(u)
E_clean = E - np.outer(E @ u, u)
print(np.allclose(E_clean @ u, 0))                              # True

# centering is a projection
n = 4
C = np.eye(n) - np.ones((n, n)) / n
z = np.array([2.0, 4.0, 6.0, 8.0])
print(C @ z, np.allclose(C @ C, C))                             # [-3. -1.  1.  3.] True

# %% [markdown]
# ## Lab 5: Haar compression

# %%
def haar(n):
    """Orthonormal Haar matrix of size n (a power of 2); rows are basis vectors."""
    H = np.array([[1.0]])
    while len(H) < n:
        top = np.kron(H, [1.0, 1.0])
        bottom = np.kron(np.eye(len(H)), [1.0, -1.0])
        H = np.vstack([top, bottom]) / np.sqrt(2)
    return H

H = haar(4)
x = np.array([9.0, 7.0, 3.0, 5.0])
c = H @ x
print(np.round(c, 4))                             # [12.      4.      1.4142 -1.4142]
print(np.allclose(H @ H.T, np.eye(4)), round(float(c @ c), 6))        # True 164.0

n = 256
t = np.linspace(0, 1, n)
signal = np.where(t < 0.3, 1.0, 3.0) + np.sin(2 * np.pi * t)
H = haar(n)
c = H @ signal
for k in (4, 16, 64):
    keep = np.argsort(np.abs(c))[-k:]
    c_k = np.zeros(n); c_k[keep] = c[keep]
    error = np.linalg.norm(signal - H.T @ c_k) / np.linalg.norm(signal)
    print(k, f"{error:.4f}")

# %% [markdown]
# ## Lab 6: Kaczmarz and Givens

# %%
def kaczmarz(A, b, sweeps):
    x = np.zeros(A.shape[1])
    for _ in range(sweeps):
        for a, beta in zip(A, b):
            x -= (a @ x - beta) / (a @ a) * a
    return x

rng = np.random.default_rng(0)
A = rng.standard_normal((100, 20)); x_true = rng.standard_normal(20)
b = A @ x_true
for sweeps in (1, 5, 20):
    print(sweeps, f"{np.linalg.norm(kaczmarz(A, b, sweeps) - x_true):.1e}")

wide = rng.standard_normal((5, 20)); d = wide @ rng.standard_normal(20)
minimum_norm = np.linalg.lstsq(wide, d, rcond=None)[0]
print(np.allclose(kaczmarz(wide, d, 500), minimum_norm))          # True

A = np.array([[3.0, 1.0], [4.0, 2.0]])
r = np.hypot(A[0, 0], A[1, 0])
c, s = A[0, 0] / r, A[1, 0] / r
G = np.array([[c, s], [-s, c]])
print(np.round(G @ A, 6) + 0.0)                   # [[5.  2.2] [0.  0.4]]

# %% [markdown]
# ## Lab 7: Protecting old predictions

# %%
rng = np.random.default_rng(3)
W = rng.standard_normal((2, 10))
X_old = rng.standard_normal((10, 4))              # four old inputs, as columns
Q, _ = np.linalg.qr(X_old)

X_new = rng.standard_normal((10, 3)); Y_new = rng.standard_normal((2, 3))
def new_loss(W):
    return float(((W @ X_new - Y_new) ** 2).sum())

before = W @ X_old
start = new_loss(W)
step = 0.5 / np.linalg.norm(X_new, 2) ** 2
for _ in range(200):
    G = 2 * (W @ X_new - Y_new) @ X_new.T
    W -= step * (G - (G @ Q) @ Q.T)
print(np.allclose(W @ X_old, before))             # True
print(new_loss(W) < 0.01 * start)                 # True

# %% [markdown]
# ## Lab 8: Orthogonal polynomials, feature selection, and alignment

# %%
# Legendre projection of |t|, using Gauss quadrature on each half of [-1, 1]
nodes, weights = np.polynomial.legendre.leggauss(10)
t = np.concatenate([(nodes - 1) / 2, (nodes + 1) / 2])
wt = np.concatenate([weights, weights]) / 2

def inner(f, g):
    return float(np.sum(wt * f * g))

f = np.abs(t)
approx = np.zeros_like(t)
for q in (np.ones_like(t), t, t**2 - 1/3):
    coef = inner(f, q) / inner(q, q)
    print(round(coef, 4) + 0.0)                   # 0.5   0.0   0.9375
    approx += coef * q

def omp(A, y, k):
    chosen, r = [], y.copy()
    for _ in range(k):
        score = np.abs(A.T @ r) / np.linalg.norm(A, axis=0)
        chosen.append(int(np.argmax(score)))
        coef = np.linalg.lstsq(A[:, chosen], y, rcond=None)[0]
        r = y - A[:, chosen] @ coef
    return sorted(chosen), float(np.linalg.norm(r))

rng = np.random.default_rng(5)
A = rng.standard_normal((100, 30))
y = 3 * A[:, 4] - 2 * A[:, 17] + 0.01 * rng.standard_normal(100)
chosen, size = omp(A, y, 2)
print(chosen, round(size, 2))                     # [4, 17] and a small residual

angle = np.radians(40)
R_true = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
Xp = rng.standard_normal((50, 2))
Yp = Xp @ R_true.T + 0.05 * rng.standard_normal((50, 2))
C = np.sum(Xp * Yp)
S = np.sum(Xp[:, 0] * Yp[:, 1] - Xp[:, 1] * Yp[:, 0])
print(round(float(np.degrees(np.arctan2(S, C)))))           # 40
