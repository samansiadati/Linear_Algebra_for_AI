# %% [markdown]
# # Chapter 5: Solutions to the Lab Exercises (L1 to L5)
# Try each exercise yourself before reading the solution.

# %%
import os
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")          # remove this line in a notebook to show plots inline
import matplotlib.pyplot as plt

os.makedirs("figures", exist_ok=True)

# %% [markdown]
# Helper function from the Code Lab (repeated so that this file runs on its own).

# %%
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

# %% [markdown]
# ## L1: the unit square under four transformations

# %%
square = np.array([[0, 1, 1, 0, 0], [0, 0, 1, 1, 0]], dtype=float)
cases = [("stretch",    [[2, 0], [0, 3]]),
         ("shear",      [[1, 1], [0, 1]]),
         ("reflection", [[0, 1], [1, 0]]),
         ("squash",     [[1, 2], [2, 4]])]
fig, axes = plt.subplots(1, 4, figsize=(13, 3.6))
for ax, (name, M) in zip(axes, cases):
    image = np.array(M) @ square
    ax.fill(*square, alpha=0.3, color="tab:blue")
    ax.fill(*image, alpha=0.3, color="tab:red")
    ax.plot(*image, color="tab:red")
    ax.set_title(f"{name}: det = {det_elim(M):g}")
    ax.set_xlim(-0.5, 3.5); ax.set_ylim(-0.5, 6.5)
    ax.set_aspect("equal"); ax.grid(alpha=0.3)
fig.savefig("figures/ch05_four_transformations.png", dpi=150, bbox_inches="tight")

# %% [markdown]
# ## L2: cofactor expansion against elimination

# %%
def det_cofactor(A):
    """Recursive expansion along the first row. Takes on the order of n! operations."""
    if len(A) == 1:
        return A[0][0]
    total = 0.0
    for j, a in enumerate(A[0]):
        minor = [row[:j] + row[j + 1:] for row in A[1:]]
        total += (-1) ** j * a * det_cofactor(minor)
    return total

rng = np.random.default_rng(0)
for n in range(4, 11):
    A = rng.standard_normal((n, n))
    t0 = time.perf_counter(); d1 = det_cofactor(A.tolist())
    t1 = time.perf_counter(); d2 = det_elim(A)
    t2 = time.perf_counter()
    print(f"n = {n:2d}  cofactor {t1 - t0:.4f} s   elimination {t2 - t1:.5f} s   "
          f"agree: {np.isclose(d1, d2)}")

# %% [markdown]
# ## L3: the unit circle becomes an ellipse

# %%
A = np.array([[3.0, 1.0], [1.0, 2.0]])
theta = np.linspace(0, 2 * np.pi, 20001)
circle = np.vstack([np.cos(theta), np.sin(theta)])
ellipse = A @ circle
radius = np.linalg.norm(ellipse, axis=0)
print(f"longest / shortest = {radius.max() / radius.min():.4f}   cond = {np.linalg.cond(A):.4f}")

fig, ax = plt.subplots(figsize=(5, 5))
ax.plot(*circle, label="unit circle")
ax.plot(*ellipse, label="image under A")
for i, style in ((radius.argmax(), "k-"), (radius.argmin(), "k--")):
    ax.plot([0, ellipse[0, i]], [0, ellipse[1, i]], style)
ax.set_aspect("equal"); ax.grid(alpha=0.3); ax.legend(loc="upper left")
fig.savefig("figures/ch05_unit_circle.png", dpi=150, bbox_inches="tight")

# %% [markdown]
# ## L4: the Hilbert experiment in single precision

# %%
for n in range(2, 13):
    i = np.arange(n)
    H = (1.0 / (i[:, None] + i[None, :] + 1)).astype(np.float32)
    x_true = np.ones(n, dtype=np.float32)
    try:
        x = np.linalg.solve(H, H @ x_true)
    except np.linalg.LinAlgError:
        print(n, "singular to working precision")
        continue
    print(f"n = {n:2d}   largest error = {np.abs(x - x_true).max():.1e}")
# The true solution is all ones, so an error near 1 means that no digit can be trusted.
# This happens at about n = 7 (the exact size depends on your machine).

# %% [markdown]
# ## L5 (challenge): ridge regression one data point at a time
# Start from (lambda I)^-1. Each new row x adds x x^T, a rank-one change.

# %%
rng = np.random.default_rng(1)
n_points, d, lam = 1000, 5, 0.1
X = rng.standard_normal((n_points, d))
y = X @ rng.standard_normal(d) + 0.1 * rng.standard_normal(n_points)

Ainv = np.eye(d) / lam
Xty = np.zeros(d)
for x, target in zip(X, y):
    Ax = Ainv @ x
    Ainv -= np.outer(Ax, Ax) / (1.0 + x @ Ax)      # Sherman-Morrison (A is symmetric)
    Xty += target * x
w_online = Ainv @ Xty
w_batch = np.linalg.solve(X.T @ X + lam * np.eye(d), X.T @ y)
print(np.allclose(w_online, w_batch), f"largest difference {np.abs(w_online - w_batch).max():.1e}")
