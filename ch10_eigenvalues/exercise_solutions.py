# %% [markdown]
# # Chapter 10: Solutions to the Lab Exercises (L1 to L6)
# Try each exercise yourself before reading the solution.

# %%
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")          # remove this line in a notebook to show plots inline
import matplotlib.pyplot as plt

os.makedirs("figures", exist_ok=True)

# %% [markdown]
# ## L1: the unit circle, its image, and the eigenvectors

# %%
A = np.array([[2.0, 1.0], [1.0, 2.0]])
t = np.linspace(0, 2 * np.pi, 400)
circle = np.vstack([np.cos(t), np.sin(t)])
w, Q = np.linalg.eigh(A)
fig, ax = plt.subplots(figsize=(5, 5))
ax.plot(*circle, color="gray"); ax.plot(*(A @ circle))
for lam, q in zip(w, Q.T):
    ax.plot([0, lam * q[0]], [0, lam * q[1]], lw=3, label=f"eigenvalue {lam:.0f}")
ax.set_aspect("equal"); ax.grid(alpha=0.3); ax.legend()
fig.savefig("figures/ch10_eigencircle.png", dpi=150, bbox_inches="tight")

# %% [markdown]
# ## L2: convergence rate of power iteration

# %%
B = np.array([[4.0, 1.0], [2.0, 3.0]])
v, errors = np.array([1.0, 0.0]), []
for k in range(25):
    v = B @ v; v /= np.linalg.norm(v)
    errors.append(np.linalg.norm(v - np.array([1.0, 1.0]) / np.sqrt(2)))
ratios = np.array(errors[1:]) / np.array(errors[:-1])
print(f"observed ratio {ratios[-1]:.3f}   predicted {2 / 5:.3f}")
fig, ax = plt.subplots(figsize=(5, 4))
ax.semilogy(errors, "o-", label="error")
ax.semilogy(errors[0] * 0.4 ** np.arange(25), "--", label="0.4^k")
ax.set_xlabel("step"); ax.legend(); ax.grid(alpha=0.3)
fig.savefig("figures/ch10_power_iteration.png", dpi=150, bbox_inches="tight")

# %% [markdown]
# ## L3: eigenvalues of a random matrix

# %%
rng = np.random.default_rng(0)
z = np.linalg.eigvals(rng.standard_normal((500, 500)) / np.sqrt(500))
fig, ax = plt.subplots(figsize=(5, 5))
ax.plot(z.real, z.imag, ".", ms=3); ax.plot(np.cos(t), np.sin(t), "k--")
ax.set_aspect("equal")
fig.savefig("figures/ch10_circular_law.png", dpi=150, bbox_inches="tight")
print(f"largest absolute value: {np.abs(z).max():.3f}")
# The eigenvalues fill the unit disc almost uniformly (the circular law).

# %% [markdown]
# ## L4: PageRank and the damping factor

# %%
M = np.array([[0, 0, 1, 0], [.5, 0, 0, 0], [.5, 1, 0, 1], [0, 0, 0, 0]])
for alpha in (0.5, 0.85, 0.95, 0.99):
    pi = np.full(4, 0.25)
    for it in range(1, 10000):
        new = alpha * M @ pi + (1 - alpha) / 4
        if np.abs(new - pi).sum() < 1e-10:
            break
        pi = new
    print(f"alpha = {alpha}: {np.round(new, 3)} after {it} iterations")

# %% [markdown]
# ## L5: the spectral norm by power iteration

# %%
rng = np.random.default_rng(1)
A = rng.standard_normal((1000, 500))
v = rng.standard_normal(500)
for _ in range(300):
    v = A.T @ (A @ v); v /= np.linalg.norm(v)
print(f"estimate {np.linalg.norm(A @ v):.4f}   exact {np.linalg.norm(A, 2):.4f}")
# Convergence can be slow here because the largest singular values are close together.

# %% [markdown]
# ## L6 (challenge): two communities and the Fiedler vector

# %%
rng = np.random.default_rng(2)
truth = np.repeat([0, 1], 30)
prob = np.where(truth[:, None] == truth[None, :], 0.4, 0.02)
W = np.triu((rng.random((60, 60)) < prob).astype(float), 1)
W = W + W.T
w, U = np.linalg.eigh(np.diag(W.sum(axis=1)) - W)
labels = (U[:, 1] > 0).astype(int)
accuracy = max(np.mean(labels == truth), np.mean(labels != truth))
print(f"second smallest eigenvalue {w[1]:.3f}   accuracy {accuracy:.2f}")
