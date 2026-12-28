# %% [markdown]
# # Chapter 7: Solutions to the Lab Exercises (L1 to L6)
# Try each exercise yourself before reading the solution.

# %%
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")          # remove this line in a notebook to show plots inline
import matplotlib.pyplot as plt

os.makedirs("figures", exist_ok=True)

# %% [markdown]
# Gram-Schmidt from the Code Lab (repeated so that this file runs on its own).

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

def loss(Q):
    """Largest deviation of Q^T Q from the identity."""
    return np.abs(Q.T @ Q - np.eye(Q.shape[1])).max()

# %% [markdown]
# ## L1: a picture of a projection

# %%
a, b = np.array([2.0, 1.0]), np.array([3.0, 4.0])
p = (a @ b) / (a @ a) * a
fig, ax = plt.subplots(figsize=(5, 5))
t = np.array([-0.2, 2.5])
ax.plot(t * a[0], t * a[1], "--", color="gray", label="line through a")
for start, end, color, name in (((0, 0), b, "tab:blue", "b"),
                                ((0, 0), p, "tab:green", "projection p"),
                                (p, b, "tab:red", "error e")):
    ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="->", color=color, lw=2))
    ax.plot([], [], color=color, label=name)
ax.set_xlim(-0.5, 5); ax.set_ylim(-0.5, 5); ax.set_aspect("equal")
ax.grid(alpha=0.3); ax.legend(loc="upper left")
fig.savefig("figures/ch07_projection.png", dpi=150, bbox_inches="tight")

# %% [markdown]
# ## L2: properties of a projection matrix

# %%
rng = np.random.default_rng(0)
A = rng.standard_normal((6, 3))
P = A @ np.linalg.solve(A.T @ A, A.T)
print(np.allclose(P @ P, P), np.allclose(P.T, P), round(float(np.trace(P)), 6))

# %% [markdown]
# ## L3: loss of orthogonality on Hilbert matrices

# %%
sizes = range(2, 13)
errors = {"classical": [], "modified": []}
for n in sizes:
    i = np.arange(n)
    H = 1.0 / (i[:, None] + i[None, :] + 1)
    errors["classical"].append(loss(gram_schmidt(H, modified=False)[0]))
    errors["modified"].append(loss(gram_schmidt(H)[0]))
fig, ax = plt.subplots(figsize=(5, 4))
for name, err in errors.items():
    ax.semilogy(list(sizes), err, "o-", label=name)
    print(f"{name:10s} at n = 12: {err[-1]:.1e}")
ax.set_xlabel("size n"); ax.set_ylabel("max |Q^T Q - I|"); ax.legend(); ax.grid(alpha=0.3)
fig.savefig("figures/ch07_orthogonality_loss.png", dpi=150, bbox_inches="tight")

# %% [markdown]
# ## L4: polynomial fitting by normal equations and by QR

# %%
x = np.linspace(0, 1, 100)
V = np.vander(x, 12, increasing=True)
w_true = np.ones(12)
y = V @ w_true
w_normal = np.linalg.solve(V.T @ V, V.T @ y)
Q, R = np.linalg.qr(V)
w_qr = np.linalg.solve(R, Q.T @ y)
print(f"normal equations: {np.abs(w_normal - w_true).max():.1e}")
print(f"QR              : {np.abs(w_qr - w_true).max():.1e}")

# %% [markdown]
# ## L5: removing a class direction

# %%
rng = np.random.default_rng(1)
labels = np.repeat([0, 1], 200)
direction = rng.standard_normal(10); direction /= np.linalg.norm(direction)
E = rng.standard_normal((400, 10)) + np.outer(3 * labels, direction)

def mean_gap(M):
    return M[labels == 1].mean(axis=0) - M[labels == 0].mean(axis=0)

u = mean_gap(E); u /= np.linalg.norm(u)
E_clean = E - np.outer(E @ u, u)
print(f"gap before: {np.linalg.norm(mean_gap(E)):.3f}   after: {np.linalg.norm(mean_gap(E_clean)):.1e}")
# The class means now coincide, but differences in other statistics could remain.

# %% [markdown]
# ## L6 (challenge): QR by Householder reflections

# %%
def householder_qr(A):
    R = np.array(A, dtype=float)
    m, n = R.shape
    Q = np.eye(m)
    for k in range(min(m - 1, n)):
        v = R[k:, k].copy()
        v[0] += np.copysign(np.linalg.norm(v), v[0])    # this sign avoids cancellation
        if np.linalg.norm(v) == 0:
            continue
        v /= np.linalg.norm(v)
        R[k:, :] -= 2 * np.outer(v, v @ R[k:, :])
        Q[:, k:] -= 2 * np.outer(Q[:, k:] @ v, v)
    return Q[:, :n], R[:n, :]

i = np.arange(12)
H = 1.0 / (i[:, None] + i[None, :] + 1)
Q, R = householder_qr(H)
print(np.allclose(Q @ R, H))
print(f"Householder      : {loss(Q):.1e}")
print(f"modified G-S     : {loss(gram_schmidt(H)[0]):.1e}")
