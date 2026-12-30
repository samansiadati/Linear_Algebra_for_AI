# %% [markdown]
# # Chapter 11: Solutions to the Lab Exercises (L1 to L6)
# Try each exercise yourself before reading the solution.

# %%
import os
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")          # remove this line in a notebook to show plots inline
import matplotlib.pyplot as plt

os.makedirs("figures", exist_ok=True)

def matrix_function(A, f):
    lam, Q = np.linalg.eigh(A)
    return (Q * f(lam)) @ Q.T

# %% [markdown]
# ## L1: three kinds of quadratic form

# %%
g = np.linspace(-2, 2, 200)
X1, X2 = np.meshgrid(g, g)
forms = [("definite", [[5, 2], [2, 2]]), ("semidefinite", [[1, 1], [1, 1]]),
         ("indefinite", [[1, 3], [3, 1]])]
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for ax, (name, M) in zip(axes, forms):
    Q = M[0][0] * X1 ** 2 + 2 * M[0][1] * X1 * X2 + M[1][1] * X2 ** 2
    ax.contour(X1, X2, Q, levels=15); ax.set_title(name); ax.set_aspect("equal")
fig.savefig("figures/ch11_quadratic_forms.png", dpi=150, bbox_inches="tight")

# %% [markdown]
# ## L2: a Gaussian sample and its ellipses

# %%
rng = np.random.default_rng(0)
Sigma = np.array([[4.0, 2.0], [2.0, 3.0]])
L = np.linalg.cholesky(Sigma)
pts = rng.standard_normal((1000, 2)) @ L.T
t = np.linspace(0, 2 * np.pi, 200)
circle = np.vstack([np.cos(t), np.sin(t)])
lam, Q = np.linalg.eigh(Sigma)
fig, ax = plt.subplots(figsize=(5, 5))
ax.plot(*pts.T, ".", ms=2, alpha=0.4)
for r in (1, 2):
    ax.plot(*(r * L @ circle), "k")
for l, q in zip(lam, Q.T):
    ax.plot([0, 2 * np.sqrt(l) * q[0]], [0, 2 * np.sqrt(l) * q[1]], "r", lw=2)
ax.set_aspect("equal")
fig.savefig("figures/ch11_gaussian.png", dpi=150, bbox_inches="tight")

# %% [markdown]
# ## L3: Cholesky against eigenvalues as a definiteness test

# %%
G = rng.standard_normal((1500, 1500))
A = G @ G.T + 1500 * np.eye(1500)
start = time.perf_counter(); np.linalg.cholesky(A); t_chol = time.perf_counter() - start
start = time.perf_counter(); np.linalg.eigvalsh(A); t_eig = time.perf_counter() - start
print(f"Cholesky {t_chol:.3f} s   eigenvalues {t_eig:.3f} s")

# %% [markdown]
# ## L4: three ways to whiten

# %%
data = rng.standard_normal((1500, 2)) @ L.T
data -= data.mean(axis=0)
S = np.cov(data, rowvar=False)
lam, Q = np.linalg.eigh(S)
whiteners = {"PCA": np.diag(1 / np.sqrt(lam)) @ Q.T,
             "ZCA": matrix_function(S, lambda v: 1 / np.sqrt(v)),
             "Cholesky": np.linalg.inv(np.linalg.cholesky(S))}
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
colour = data[:, 0]                      # colour shows where each point ends up
for ax, (name, W) in zip(axes, whiteners.items()):
    Z = data @ W.T
    ax.scatter(*Z.T, c=colour, s=3); ax.set_title(name); ax.set_aspect("equal")
    print(name, np.allclose(np.cov(Z, rowvar=False), np.eye(2)))
fig.savefig("figures/ch11_whitening.png", dpi=150, bbox_inches="tight")

# %% [markdown]
# ## L5: conjugate gradients against gradient descent

# %%
Qr, _ = np.linalg.qr(rng.standard_normal((100, 100)))
A = (Qr * np.linspace(1, 100, 100)) @ Qr.T
b = rng.standard_normal(100)
exact = np.linalg.solve(A, b)
x, r = np.zeros(100), b.copy(); p = r.copy(); cg = []
for k in range(60):
    Ap = A @ p; alpha = (r @ r) / (p @ Ap)
    x += alpha * p; r_new = r - alpha * Ap
    p = r_new + (r_new @ r_new) / (r @ r) * p; r = r_new
    cg.append(np.linalg.norm(x - exact))
x, gd = np.zeros(100), []
for k in range(60):
    x -= 2 / 101 * (A @ x - b)
    gd.append(np.linalg.norm(x - exact))
fig, ax = plt.subplots(figsize=(5, 4))
ax.semilogy(gd, label="gradient descent"); ax.semilogy(cg, label="conjugate gradients")
ax.set_xlabel("step"); ax.set_ylabel("error"); ax.legend(); ax.grid(alpha=0.3)
fig.savefig("figures/ch11_cg_convergence.png", dpi=150, bbox_inches="tight")
print(f"after 60 steps: gradient descent {gd[-1]:.1e}, conjugate gradients {cg[-1]:.1e}")

# %% [markdown]
# ## L6 (challenge): alternating projections for a correlation matrix

# %%
R = np.array([[1.0, 0.9, 0.9], [0.9, 1.0, -0.9], [0.9, -0.9, 1.0]])
X = R.copy()
for it in range(1, 1001):
    Y = matrix_function(X, lambda v: np.maximum(v, 0))
    X = Y.copy(); np.fill_diagonal(X, 1.0)
    if np.linalg.eigvalsh(X)[0] > -1e-10:
        break
print(it, "iterations")
print(np.round(X, 4))
print(np.round(np.linalg.eigvalsh(X), 6) + 0.0)
# This finds a valid correlation matrix. Higham's method adds a correction step
# that is needed to obtain the *nearest* one in general.
