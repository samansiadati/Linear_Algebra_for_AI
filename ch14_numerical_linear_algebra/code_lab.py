# %% [markdown]
# # Linear Algebra for AI: Chapter 14, Matrix Factorizations and Numerical Linear Algebra
# ## Code Lab
#
# Companion code for Chapter 14. Requires Python 3.10+, NumPy, and (for Lab 7) SciPy.
# Type the examples yourself, change them, and try to predict each output before you run the code.

# %% [markdown]
# ## Lab 1: Floating point

# %%
import numpy as np

print(0.1 + 0.2 == 0.3, abs(0.1 + 0.2 - 0.3) < 1e-12)      # False True
print(np.finfo(np.float64).eps, np.finfo(np.float32).eps)
print(1.0 + 1e-16 == 1.0)                                  # True
print((1e16 + 1.0) - 1e16, (1e16 - 1e16) + 1.0)            # 0.0 1.0

b, c = -1e8, 1.0
naive = (-b - np.sqrt(b * b - 4 * c)) / 2
stable = 2 * c / (-b + np.sqrt(b * b - 4 * c))
print(f"{naive:.3e}  {stable:.3e}")                        # 7.451e-09  1.000e-08

values = np.full(10_000_000, 0.1, dtype=np.float32)
print(float(np.cumsum(values)[-1]))                        # one after another
print(float(values.sum()))                                 # pairwise: much better

def kahan(xs):
    total, lost = np.float32(0), np.float32(0)
    for x in xs:
        y = x - lost
        new = total + y
        lost = (new - total) - y
        total = new
    return total

print(float(kahan(values[:1_000_000])))                    # 100000.0

# %% [markdown]
# ## Lab 2: LU factorization

# %%
def lu(A, pivot=True):
    """Return perm, L, U with A[perm] = L U."""
    U = np.array(A, dtype=float)
    n = len(U)
    L, perm = np.eye(n), np.arange(n)
    for k in range(n - 1):
        if pivot:
            p = k + np.argmax(np.abs(U[k:, k]))
            U[[k, p]] = U[[p, k]]
            perm[[k, p]] = perm[[p, k]]
            L[[k, p], :k] = L[[p, k], :k]
        L[k + 1:, k] = U[k + 1:, k] / U[k, k]
        U[k + 1:, k:] -= np.outer(L[k + 1:, k], U[k, k:])
    return perm, L, np.triu(U)

A = np.array([[2.0, 1, 1], [4, -6, 0], [-2, 7, 2]])
_, L, U = lu(A, pivot=False)
print(L); print(U)
perm, L, U = lu(A)
print(np.allclose(L @ U, A[perm]), bool(np.abs(L).max() <= 1))      # True True

def forward(L, b):
    y = np.zeros(len(b))
    for i in range(len(b)):
        y[i] = (b[i] - L[i, :i] @ y[:i]) / L[i, i]
    return y

def backward(U, y):
    x = np.zeros(len(y))
    for i in range(len(y) - 1, -1, -1):
        x[i] = (y[i] - U[i, i + 1:] @ x[i + 1:]) / U[i, i]
    return x

b = np.array([5.0, -2, 9])
print(backward(U, forward(L, b[perm])))                             # [1. 1. 2.]

# %% [markdown]
# ## Lab 3: Pivoting and growth

# %%
T = np.array([[1e-20, 1.0], [1.0, 1.0]]); rhs = np.array([1.0, 2.0])
for pivot in (False, True):
    perm, L, U = lu(T, pivot)
    print(pivot, backward(U, forward(L, rhs[perm])))        # [0. 1.]  then  [1. 1.]

def worst(n):
    W = np.eye(n) - np.tril(np.ones((n, n)), -1)
    W[:, -1] = 1
    return W

rng = np.random.default_rng(0)
for n in (10, 30, 60):
    W = worst(n)
    x_true = rng.standard_normal(n)
    x = np.linalg.solve(W, W @ x_true)
    growth = np.abs(lu(W)[2]).max()
    print(n, f"growth {growth:.1e}  cond {np.linalg.cond(W):.0f}  "
             f"error {np.abs(x - x_true).max():.0e}")

# %% [markdown]
# ## Lab 4: Backward error, and a Cholesky update

# %%
def backward_error(A, x, b):
    return np.linalg.norm(b - A @ x) / (np.linalg.norm(A, 2) * np.linalg.norm(x)
                                        + np.linalg.norm(b))

i = np.arange(12)
H = 1.0 / (i[:, None] + i[None, :] + 1)
x_true = np.ones(12); h = H @ x_true
x = np.linalg.solve(H, h)
print(f"backward {backward_error(H, x, h):.0e}   "
      f"forward {np.abs(x - x_true).max():.0e}")          # tiny, and large

def cholesky_update(L, v):
    """Factor of L L^T + v v^T."""
    L, v = L.copy(), v.copy()
    for k in range(len(v)):
        r = np.hypot(L[k, k], v[k])
        c, s = r / L[k, k], v[k] / L[k, k]
        L[k, k] = r
        L[k + 1:, k] = (L[k + 1:, k] + s * v[k + 1:]) / c
        v[k + 1:] = c * v[k + 1:] - s * L[k + 1:, k]
    return L

G = rng.standard_normal((6, 6)); S = G @ G.T + np.eye(6); v = rng.standard_normal(6)
new = cholesky_update(np.linalg.cholesky(S), v)
print(np.allclose(new @ new.T, S + np.outer(v, v)))       # True

# %% [markdown]
# ## Lab 5: Householder QR

# %%
def householder_qr(A):
    R = np.array(A, dtype=float)
    m, n = R.shape
    Q = np.eye(m)
    for k in range(min(m - 1, n)):
        v = R[k:, k].copy()
        v[0] += np.copysign(np.linalg.norm(v), v[0])
        v /= np.linalg.norm(v)
        R[k:, :] -= 2 * np.outer(v, v @ R[k:, :])
        Q[:, k:] -= 2 * np.outer(Q[:, k:] @ v, v)
    return Q[:, :n], np.triu(R[:n, :])

Q, R = householder_qr(H)
print(np.allclose(Q @ R, H), f"{np.abs(Q.T @ Q - np.eye(12)).max():.0e}")
_, R = householder_qr(np.array([[2.0], [2.0], [1.0]]))
print(np.round(R, 6))                                     # [[-3.]]

# %% [markdown]
# ## Lab 6: Iterative methods

# %%
def iterate(A, b, M, tol=1e-10, max_iter=10000):
    x = np.zeros_like(b)
    N = M - A
    for k in range(1, max_iter + 1):
        x = np.linalg.solve(M, N @ x + b)
        if np.linalg.norm(b - A @ x) < tol * np.linalg.norm(b):
            return x, k
    return x, max_iter

A = np.array([[4.0, 1], [1, 3]]); b = np.array([1.0, 2])
for name, M in (("Jacobi", np.diag(np.diag(A))), ("Gauss-Seidel", np.tril(A))):
    x, k = iterate(A, b, M)
    rho = np.max(np.abs(np.linalg.eigvals(np.linalg.solve(M, M - A))))
    print(f"{name:12s} {np.round(x, 4)}  steps {k}  rho {rho:.3f}")

def cg(A, b, Minv, tol=1e-8):
    x = np.zeros_like(b); r = b.copy(); z = Minv * r; p = z.copy()
    for k in range(1, 5000):
        Ap = A @ p
        alpha = (r @ z) / (p @ Ap)
        x += alpha * p
        r_new = r - alpha * Ap
        if np.linalg.norm(r_new) < tol * np.linalg.norm(b):
            return x, k
        z_new = Minv * r_new
        p = z_new + (r_new @ z_new) / (r @ z) * p
        r, z = r_new, z_new
    return x, k

n = 200
B = np.diag(np.ones(n - 1), 1)
T = 3 * np.eye(n) - B - B.T
scale = np.logspace(0, 3, n)
A = T * np.outer(scale, scale)                            # badly scaled
rhs = rng.standard_normal(n)
print("plain CG         ", cg(A, rhs, np.ones(n))[1])
print("preconditioned CG", cg(A, rhs, 1 / np.diag(A))[1])

# %% [markdown]
# ## Lab 7: Sparse matrices

# %%
def to_csr(A):
    rows, cols = np.nonzero(A)
    indptr = np.zeros(len(A) + 1, dtype=int)
    np.add.at(indptr, rows + 1, 1)
    return A[rows, cols], cols, np.cumsum(indptr)

def csr_matvec(data, indices, indptr, x):
    return np.array([data[a:b] @ x[indices[a:b]] for a, b in zip(indptr[:-1], indptr[1:])])

A = np.array([[10, 0, 0, 2], [0, 3, 0, 0], [0, 0, 0, 0], [1, 0, 4, 5]], dtype=float)
data, indices, indptr = to_csr(A)
print(data, indices, indptr)
x = np.arange(1.0, 5.0)
print(np.allclose(csr_matvec(data, indices, indptr, x), A @ x))     # True

import scipy.sparse as sp
from scipy.sparse.linalg import splu

n = 100_000
T = sp.diags([-1, 2.5, -1], [-1, 0, 1], shape=(n, n), format="csc")
print(T.nnz, f"{(T.data.nbytes + T.indices.nbytes + T.indptr.nbytes) / 1e6:.1f} MB")
y = splu(T).solve(np.ones(n))
print(bool(np.linalg.norm(T @ y - 1) < 1e-8))                      # True

def arrow(n, first):
    M = np.eye(n) * n
    k = 0 if first else n - 1
    M[k, :] = 1; M[:, k] = 1; M[k, k] = n
    return sp.csc_matrix(M)

for first in (True, False):
    f = splu(arrow(200, first), permc_spec="NATURAL", diag_pivot_thresh=0)
    print(first, f.L.nnz + f.U.nnz)                                # fill-in, then none

# %% [markdown]
# ## Lab 8: Numerics in AI

# %%
def logsumexp(z):
    m = z.max()
    return m + np.log(np.sum(np.exp(z - m)))

def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()

z = np.array([1000.0, 1001.0, 1002.0])
print(np.round(softmax(z), 4), round(float(logsumexp(z)), 4))

w = rng.standard_normal(10000).astype(np.float32)
def quantize(w):
    s = np.abs(w).max() / 127
    return np.round(w / s).astype(np.int8), s

for name, values in (("clean", w), ("one outlier", np.append(w, np.float32(100)))):
    q, s = quantize(values)
    print(f"{name:12s} mean error {np.mean(np.abs(q * s - values)):.4f}")
print(np.float16(65504) + np.float16(16), np.float16(1e-8))         # overflow, underflow
