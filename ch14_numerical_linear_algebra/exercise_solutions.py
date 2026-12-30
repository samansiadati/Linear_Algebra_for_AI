# %% [markdown]
# # Chapter 14: Solutions to the Lab Exercises (L1 to L6)
# Try each exercise yourself before reading the solution. Timings depend on your machine.

# %%
import os
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")          # remove this line in a notebook to show plots inline
import matplotlib.pyplot as plt

os.makedirs("figures", exist_ok=True)
rng = np.random.default_rng(0)

def timed(f):
    start = time.perf_counter()
    result = f()
    return result, time.perf_counter() - start

# %% [markdown]
# ## L1: the error of the forward difference

# %%
h = np.logspace(-16, 0, 200)
error = np.abs((np.exp(1 + h) - np.exp(1)) / h - np.exp(1))
fig, ax = plt.subplots(figsize=(5.5, 4))
ax.loglog(h, error + 1e-17); ax.set_xlabel("h"); ax.set_ylabel("error"); ax.grid(alpha=0.3)
fig.savefig("figures/ch14_finite_difference.png", dpi=150, bbox_inches="tight")
print(f"best h is about {h[np.argmin(error)]:.0e}")
# Large h: truncation error, proportional to h. Small h: cancellation, proportional to u / h.

# %% [markdown]
# ## L2: LDL^T factorization

# %%
def ldl(A):
    n = len(A)
    L, d = np.eye(n), np.zeros(n)
    for j in range(n):
        d[j] = A[j, j] - (L[j, :j] ** 2) @ d[:j]
        L[j + 1:, j] = (A[j + 1:, j] - L[j + 1:, :j] @ (d[:j] * L[j, :j])) / d[j]
    return L, d

G = rng.standard_normal((6, 6))
A = G @ G.T + np.eye(6)
L, d = ldl(A)
print(np.allclose((L * d) @ L.T, A), bool(np.all(d > 0)))

# %% [markdown]
# ## L3: timing the factorizations

# %%
for n in (500, 1000, 2000):
    G = rng.standard_normal((n, n))
    S = G @ G.T + n * np.eye(n)
    b = rng.standard_normal(n)
    _, t_lu = timed(lambda: np.linalg.solve(S, b))       # LU, then two triangular solves
    _, t_chol = timed(lambda: np.linalg.cholesky(S))
    _, t_qr = timed(lambda: np.linalg.qr(S))
    print(f"n = {n}: LU {t_lu:.3f} s   Cholesky {t_chol:.3f} s   QR {t_qr:.3f} s")

# %% [markdown]
# ## L4: a triple loop against the library

# %%
n = 150
P, Q = rng.standard_normal((n, n)), rng.standard_normal((n, n))

def loops():
    C = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            for k in range(n):
                C[i, j] += P[i, k] * Q[k, j]
    return C

C1, t_loop = timed(loops)
C2, t_lib = timed(lambda: P @ Q)
print(np.allclose(C1, C2), f"loops {t_loop:.2f} s, library {t_lib:.5f} s")

# %% [markdown]
# ## L5: a tridiagonal solver in order n time

# %%
def tridiagonal_solve(lower, diag, upper, b):
    """No pivoting: safe for diagonally dominant or positive definite systems."""
    n = len(diag)
    d, y = diag.astype(float).copy(), b.astype(float).copy()
    for i in range(1, n):
        m = lower[i - 1] / d[i - 1]
        d[i] -= m * upper[i - 1]
        y[i] -= m * y[i - 1]
    x = np.zeros(n)
    x[-1] = y[-1] / d[-1]
    for i in range(n - 2, -1, -1):
        x[i] = (y[i] - upper[i] * x[i + 1]) / d[i]
    return x

n = 1000
low, mid, up = -np.ones(n - 1), 2.5 * np.ones(n), -np.ones(n - 1)
b = rng.standard_normal(n)
T = np.diag(mid) + np.diag(low, -1) + np.diag(up, 1)
print(np.allclose(tridiagonal_solve(low, mid, up, b), np.linalg.solve(T, b)))

# %% [markdown]
# ## L6 (challenge): one level of Strassen

# %%
def strassen_once(A, B):
    k = len(A) // 2
    a, b, c, d = A[:k, :k], A[:k, k:], A[k:, :k], A[k:, k:]
    e, f, g, h = B[:k, :k], B[:k, k:], B[k:, :k], B[k:, k:]
    p1, p2, p3 = a @ (f - h), (a + b) @ h, (c + d) @ e
    p4, p5 = d @ (g - e), (a + d) @ (e + h)
    p6, p7 = (b - d) @ (g + h), (a - c) @ (e + f)
    return np.block([[p5 + p4 - p2 + p6, p1 + p2], [p3 + p4, p1 + p5 - p3 - p7]])

A = rng.standard_normal((512, 512)).astype(np.float32)
B = rng.standard_normal((512, 512)).astype(np.float32)
exact = A.astype(np.float64) @ B.astype(np.float64)
for name, C in (("ordinary", A @ B), ("Strassen", strassen_once(A, B))):
    print(f"{name:9s} largest error {np.abs(C - exact).max():.1e}")
