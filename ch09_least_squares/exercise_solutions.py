# %% [markdown]
# # Chapter 9: Solutions to the Lab Exercises (L1 to L6)
# Try each exercise yourself before reading the solution.

# %%
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")          # remove this line in a notebook to show plots inline
import matplotlib.pyplot as plt

os.makedirs("figures", exist_ok=True)

def ridge(X, y, lam):
    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ y)

# %% [markdown]
# ## L1: the five points, the line, and the residuals

# %%
x = np.array([1.0, 2, 3, 4, 5]); y = np.array([2.0, 3, 5, 4, 6])
X = np.column_stack([np.ones_like(x), x])
w = np.linalg.lstsq(X, y, rcond=None)[0]
fig, ax = plt.subplots(figsize=(5, 4))
ax.plot(x, X @ w, label="fitted line")
ax.vlines(x, X @ w, y, colors="tab:red", label="residuals")
ax.plot(x, y, "ko", label="data")
ax.legend(); ax.grid(alpha=0.3)
fig.savefig("figures/ch09_line_fit.png", dpi=150, bbox_inches="tight")

# %% [markdown]
# ## L2: contours and the path of gradient descent

# %%
target = np.array([1.0, 1.0])
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
grid = np.linspace(-0.5, 2.0, 200)
G1, G2 = np.meshgrid(grid, grid)
for ax, (name, A) in zip(axes, (("well conditioned", np.diag([1.0, 0.8])),
                                ("badly conditioned", np.diag([3.0, 0.5])))):
    b = A @ target
    f = (A[0, 0] * G1 - b[0]) ** 2 + (A[1, 1] * G2 - b[1]) ** 2
    ax.contour(G1, G2, f, levels=20, linewidths=0.6)
    eta = 1.7 / np.linalg.norm(A, 2) ** 2
    path = [np.array([0.0, 0.0])]
    for _ in range(25):
        path.append(path[-1] - eta * A.T @ (A @ path[-1] - b))
    ax.plot(*np.array(path).T, "o-", ms=3, color="tab:red")
    ax.set_title(name); ax.set_aspect("equal")
fig.savefig("figures/ch09_gradient_descent.png", dpi=150, bbox_inches="tight")

# %% [markdown]
# ## L3: ridge weights against lambda for nearly identical features

# %%
rng = np.random.default_rng(1)
t = rng.standard_normal(50)
X = np.column_stack([t, t + 0.001 * rng.standard_normal(50)])
y = 2 * t + 0.1 * rng.standard_normal(50)
lams = np.logspace(-7, 3, 200)
W = np.array([ridge(X, y, lam) for lam in lams])
fig, ax = plt.subplots(figsize=(5, 4))
ax.semilogx(lams, W[:, 0], label="weight 1"); ax.semilogx(lams, W[:, 1], label="weight 2")
ax.set_xlabel("lambda"); ax.legend(); ax.grid(alpha=0.3)
fig.savefig("figures/ch09_ridge_path.png", dpi=150, bbox_inches="tight")

# %% [markdown]
# ## L4: choosing lambda by leave-one-out

# %%
rng = np.random.default_rng(2)
x = rng.random(20); y = np.sin(2 * np.pi * x) + 0.2 * rng.standard_normal(20)
F = np.polynomial.legendre.legvander(2 * x - 1, 12)
D = np.eye(F.shape[1]); D[0, 0] = 0.0                   # do not penalize the intercept

def loo(lam):
    H = F @ np.linalg.solve(F.T @ F + lam * D, F.T)
    return np.mean(((y - H @ y) / (1 - np.diag(H))) ** 2)

lams = np.logspace(-6, 2, 81)
scores = [loo(lam) for lam in lams]
best = lams[int(np.argmin(scores))]
print(f"best lambda = {best:.2e}   leave-one-out error = {min(scores):.3f}")

# %% [markdown]
# ## L5: recursive least squares

# %%
rng = np.random.default_rng(3)
X = rng.standard_normal((500, 4)); y = X @ np.array([1.0, -1, 2, 0.5]) + 0.1 * rng.standard_normal(500)
lam = 0.1
P, w = np.eye(4) / lam, np.zeros(4)
for row, target_value in zip(X, y):
    Pr = P @ row
    gain = Pr / (1 + row @ Pr)
    w += gain * (target_value - row @ w)
    P -= np.outer(gain, Pr)
print(np.allclose(w, ridge(X, y, lam)))

# %% [markdown]
# ## L6 (challenge): double descent with a ridge penalty

# %%
def experiment(p, seed, lam, n=40, d=10, noise=0.3):
    rng = np.random.default_rng(seed)
    beta = rng.standard_normal(d) / np.sqrt(d)
    X, X_test = rng.standard_normal((n, d)), rng.standard_normal((1000, d))
    y = X @ beta + noise * rng.standard_normal(n)
    W = rng.standard_normal((d, p)) / np.sqrt(d)
    F, F_test = np.maximum(X @ W, 0), np.maximum(X_test @ W, 0)
    w = np.linalg.pinv(F) @ y if lam == 0 else ridge(F, y, lam)
    return np.mean((F_test @ w - X_test @ beta) ** 2)

sizes = [5, 10, 20, 30, 35, 40, 45, 50, 80, 200, 1000]
fig, ax = plt.subplots(figsize=(5.5, 4))
for lam in (0, 0.01, 0.1):
    errors = [np.median([experiment(p, s, lam) for s in range(50)]) for p in sizes]
    ax.loglog(sizes, errors, "o-", label=f"lambda = {lam}")
    print(f"lambda = {lam}: error at p = 40 is {errors[sizes.index(40)]:.3f}")
ax.set_xlabel("number of features p"); ax.set_ylabel("median test error")
ax.legend(); ax.grid(alpha=0.3)
fig.savefig("figures/ch09_double_descent.png", dpi=150, bbox_inches="tight")
# The penalty lowers the peak sharply.
