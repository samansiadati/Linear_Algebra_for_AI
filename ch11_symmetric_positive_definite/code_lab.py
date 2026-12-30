# %% [markdown]
# # Linear Algebra for AI: Chapter 11, Symmetric and Positive Definite Matrices
# ## Code Lab
#
# Companion code for Chapter 11. Requires Python 3.10+ and NumPy.
# Type the examples yourself, change them, and try to predict each output before you run the code.

# %% [markdown]
# ## Lab 1: The spectral theorem

# %%
import numpy as np

A = np.array([[2.0, 1.0], [1.0, 2.0]])
lam, Q = np.linalg.eigh(A)
print(np.round(lam, 6))                                  # [1. 3.]
print(np.allclose(Q.T @ Q, np.eye(2)))                   # True
print(np.allclose(Q @ np.diag(lam) @ Q.T, A))            # True
print(np.allclose(sum(l * np.outer(q, q) for l, q in zip(lam, Q.T)), A))   # True

def matrix_function(A, f):
    lam, Q = np.linalg.eigh(A)
    return (Q * f(lam)) @ Q.T

root = matrix_function(A, np.sqrt)
print(np.round(root, 4))
print(np.allclose(root @ root, A))                       # True

B = np.eye(3) + np.ones((3, 3))
print(np.round(np.linalg.eigvalsh(B), 6))                # [1. 1. 4.]

# %% [markdown]
# ## Lab 2: Quadratic forms and the Rayleigh quotient

# %%
def classify(A, tol=1e-10):
    lam = np.linalg.eigvalsh(A)
    if np.all(lam > tol):   return "positive definite"
    if np.all(lam >= -tol): return "positive semidefinite"
    if np.all(lam < -tol):  return "negative definite"
    if np.all(lam <= tol):  return "negative semidefinite"
    return "indefinite"

for M in ([[5, 2], [2, 2]], [[1, 1], [1, 1]], [[1, 3], [3, 1]], [[-2, 0], [0, -1]]):
    print(classify(np.array(M, dtype=float)))

M = np.array([[5.0, 2.0], [2.0, 2.0]])
rng = np.random.default_rng(0)
X = rng.standard_normal((100000, 2))
r = np.einsum("ij,jk,ik->i", X, M, X) / np.sum(X ** 2, axis=1)
print(round(float(r.min()), 3), round(float(r.max()), 3))       # 1.0 6.0

# the skew part does not contribute
N = rng.standard_normal((4, 4)); x = rng.standard_normal(4)
print(np.isclose(x @ N @ x, x @ ((N + N.T) / 2) @ x))           # True

# %% [markdown]
# ## Lab 3: Cholesky from scratch

# %%
def cholesky(A):
    A = np.asarray(A, dtype=float)
    n = len(A)
    L = np.zeros((n, n))
    for j in range(n):
        s = A[j, j] - L[j, :j] @ L[j, :j]
        if s <= 0:
            raise ValueError("matrix is not positive definite")
        L[j, j] = np.sqrt(s)
        L[j + 1:, j] = (A[j + 1:, j] - L[j + 1:, :j] @ L[j, :j]) / L[j, j]
    return L

A = np.array([[4, 12, -16], [12, 37, -43], [-16, -43, 98]], dtype=float)
L = cholesky(A)
print(L)
print(np.allclose(L, np.linalg.cholesky(A)))                    # True
print(round(float(2 * np.log(np.diag(L)).sum()), 6),
      round(float(np.linalg.slogdet(A)[1]), 6))                 # 3.583519 3.583519
print([round(float(np.linalg.det(A[:k, :k])), 6) for k in (1, 2, 3)])    # [4.0, 4.0, 36.0]

try:
    cholesky([[1, 2], [2, 1]])
except ValueError as err:
    print(err)

R = np.array([[1.0, 0.9, 0.9], [0.9, 1.0, -0.9], [0.9, -0.9, 1.0]])
print(np.round(np.linalg.eigvalsh(R), 4))                       # [-0.8  1.9  1.9]
fixed = matrix_function(R, lambda lam: np.maximum(lam, 0))
print(classify(fixed))                                          # positive semidefinite
print(np.round(fixed, 3))

# %% [markdown]
# ## Lab 4: Covariance, whitening, and sampling

# %%
X = np.array([[2.0, 1], [3, 4], [5, 4], [6, 7]])
Xc = X - X.mean(axis=0)
S = Xc.T @ Xc / (len(X) - 1)
print(np.round(S, 4))
print(np.allclose(S, np.cov(X, rowvar=False)))                  # True
print(np.round(np.linalg.eigvalsh(S), 3))                       # [0.45  8.883]

rng = np.random.default_rng(1)
mu = np.array([1.0, -2.0])
Sigma = np.array([[4.0, 2.0], [2.0, 3.0]])
Z = rng.standard_normal((200000, 2))
samples = mu + Z @ np.linalg.cholesky(Sigma).T
print(np.round(samples.mean(axis=0), 1))                        # [ 1. -2.]
print(np.round(np.cov(samples, rowvar=False), 1))

W_zca = matrix_function(Sigma, lambda lam: 1 / np.sqrt(lam))
W_chol = np.linalg.inv(np.linalg.cholesky(Sigma))
for W in (W_zca, W_chol):
    print(np.allclose(W @ Sigma @ W.T, np.eye(2)))              # True

few = rng.standard_normal((5, 20))                              # 5 observations, 20 features
S = np.cov(few, rowvar=False)
shrunk = 0.9 * S + 0.1 * np.trace(S) / 20 * np.eye(20)
print(np.linalg.matrix_rank(S), np.linalg.matrix_rank(shrunk))  # 4 20

# %% [markdown]
# ## Lab 5: Conjugate gradients and Newton's method

# %%
def conjugate_gradient(A, b, tol=1e-10, max_iter=1000):
    x = np.zeros_like(b)
    r = b.copy(); p = r.copy()
    for k in range(1, max_iter + 1):
        Ap = A @ p
        alpha = (r @ r) / (p @ Ap)
        x += alpha * p
        r_new = r - alpha * Ap
        if np.linalg.norm(r_new) < tol * np.linalg.norm(b):
            return x, k
        p = r_new + (r_new @ r_new) / (r @ r) * p
        r = r_new
    return x, max_iter

rng = np.random.default_rng(2)
Qr, _ = np.linalg.qr(rng.standard_normal((100, 100)))
for eigen in (np.repeat([1.0, 5.0, 10.0], [30, 30, 40]), np.linspace(1, 100, 100)):
    A = (Qr * eigen) @ Qr.T
    b = rng.standard_normal(100)
    x, k = conjugate_gradient(A, b)
    print(len(np.unique(eigen)), k, np.allclose(A @ x, b))

# Newton's method on f(x, y) = exp(x + y) + x^2 + 2 y^2
def grad(v):
    e = np.exp(v.sum())
    return np.array([e + 2 * v[0], e + 4 * v[1]])
def hess(v):
    e = np.exp(v.sum())
    return np.array([[e + 2, e], [e, e + 4]])

v = np.array([1.0, 1.0])
for k in range(6):
    v = v - np.linalg.solve(hess(v), grad(v))
    print(k, f"{np.linalg.norm(grad(v)):.1e}")
print(np.round(v, 4), classify(hess(v)))

# %% [markdown]
# ## Lab 6: Kernels and discriminants

# %%
def rbf(X, Y, ell=1.0):
    d2 = ((X[:, None, :] - Y[None, :, :]) ** 2).sum(axis=2)
    return np.exp(-d2 / (2 * ell ** 2))

rng = np.random.default_rng(3)
P = rng.standard_normal((50, 3))
for K in (P @ P.T, (1 + P @ P.T) ** 2, rbf(P, P)):
    print(bool(np.linalg.eigvalsh(K).min() > -1e-8))            # True

# Gaussian process regression with a Cholesky factorization
x = np.linspace(0, 5, 15)[:, None]
y = np.sin(x[:, 0]) + 0.1 * rng.standard_normal(15)
K = rbf(x, x) + 0.01 * np.eye(15)
L = np.linalg.cholesky(K)
alpha = np.linalg.solve(L.T, np.linalg.solve(L, y))
for point in (2.5, 8.0):
    x_new = np.array([[point]])
    k = rbf(x_new, x)[0]
    v = np.linalg.solve(L, k)
    print(point, round(float(k @ alpha), 2), round(float(np.sqrt(1 - v @ v)), 2))

# Fisher's discriminant
C = np.array([[3.0, 2.5], [2.5, 3.0]])
A1 = rng.multivariate_normal([0, 0], C, 500)
A2 = rng.multivariate_normal([1, -1], C, 500)
m1, m2 = A1.mean(axis=0), A2.mean(axis=0)
Sw = np.cov(A1, rowvar=False) + np.cov(A2, rowvar=False)
def J(w):
    return float((w @ (m1 - m2)) ** 2 / (w @ Sw @ w))
w_fisher = np.linalg.solve(Sw, m1 - m2)
print(round(J(w_fisher), 2), round(J(m1 - m2), 2), bool(J(w_fisher) >= J(m1 - m2)))

# %% [markdown]
# ## Lab 7: Perturbations and multidimensional scaling

# %%
rng = np.random.default_rng(4)
G = rng.standard_normal((6, 6)); A = (G + G.T) / 2
G = rng.standard_normal((6, 6)); E = 0.01 * (G + G.T)
shift = np.linalg.eigvalsh(A + E) - np.linalg.eigvalsh(A)
e = np.linalg.eigvalsh(E)
print(bool(shift.min() >= e[0] - 1e-12 and shift.max() <= e[-1] + 1e-12))   # True

# nearly equal eigenvalues: the eigenvectors turn a lot
for noise in ([[0, 0], [0, 0]], [[0, 1e-6], [1e-6, 0]]):
    M = np.diag([1.0, 1.0 + 1e-9]) + np.array(noise)
    q = np.linalg.eigh(M)[1][:, 0]
    print(np.round(np.abs(q), 3))                  # [1. 0.]  then  [0.707 0.707]

D = np.array([[0, 1, 9], [1, 0, 4], [9, 4, 0]], dtype=float)
C = np.eye(3) - np.ones((3, 3)) / 3
lam, Q = np.linalg.eigh(-0.5 * C @ D @ C)
print(round(float(lam[-1]), 4))                    # 4.6667
coords = Q[:, -1] * np.sqrt(lam[-1])
print(np.allclose((coords[:, None] - coords[None, :]) ** 2, D))     # True
