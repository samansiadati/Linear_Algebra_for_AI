# %% [markdown]
# # Linear Algebra for AI: Chapter 10, Eigenvalues and Eigenvectors
# ## Code Lab
#
# Companion code for Chapter 10. Requires Python 3.10+ and NumPy.
# Type the examples yourself, change them, and try to predict each output before you run the code.

# %% [markdown]
# ## Lab 1: Eigenpairs

# %%
import numpy as np

def eig_sorted(A):
    vals, vecs = np.linalg.eig(A)
    if np.allclose(vals.imag, 0):             # newer NumPy returns complex
        vals, vecs = vals.real, vecs.real
    order = np.argsort(-vals.real)
    vals, vecs = vals[order], vecs[:, order]
    for j in range(vecs.shape[1]):            # largest entry becomes 1
        vecs[:, j] /= vecs[np.argmax(np.round(np.abs(vecs[:, j]), 8)), j]
    return vals, vecs

B = np.array([[4.0, 1.0], [2.0, 3.0]])
vals, vecs = eig_sorted(B)
print(np.round(vals, 6))                              # [5. 2.]
print(np.round(vecs, 6))
print(np.allclose(B @ vecs, vecs * vals))             # True
print(np.isclose(vals.sum(), np.trace(B)), np.isclose(vals.prod(), np.linalg.det(B)))

C = np.array([[2.0, 1, 0], [1, 2, 1], [0, 1, 2]])
w, Q = np.linalg.eigh(C)                              # for symmetric matrices
print(np.round(w, 4))                                 # [0.5858 2.     3.4142]
print(np.allclose(Q.T @ Q, np.eye(3)))                # True

t = np.pi / 3
R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
z = np.linalg.eigvals(R)
print(np.round(np.abs(z), 6), np.round(np.degrees(np.angle(z)), 6))

# %% [markdown]
# ## Lab 2: Diagonalization and powers

# %%
F = np.array([[1.0, 1.0], [1.0, 0.0]])
vals, P = np.linalg.eigh(F)               # F is symmetric

def power_by_eig(k):
    return (P @ np.diag(vals ** k) @ np.linalg.inv(P))

for k in (5, 10, 30):
    print(k, int(round(power_by_eig(k)[0, 1])), int(np.linalg.matrix_power(F, k)[0, 1]))
# 5 5 5 / 10 55 55 / 30 832040 832040

# a defective matrix: the computed eigenvectors are (almost) parallel
H = np.array([[1.0, 1.0], [0.0, 1.0]])
_, V = np.linalg.eig(H)
print(np.linalg.cond(V) > 1e12)                       # True

# transient growth although the spectral radius is 0.5
N = np.array([[0.5, 10.0], [0.0, 0.5]])
for k in (1, 3, 10, 30):
    print(k, f"{np.linalg.norm(np.linalg.matrix_power(N, k), 2):.1e}")

# %% [markdown]
# ## Lab 3: Iterative methods

# %%
def rayleigh(A, v):
    return float(v @ A @ v / (v @ v))

def power_iteration(A, steps=200, seed=0):
    v = np.random.default_rng(seed).standard_normal(len(A))
    for _ in range(steps):
        v = A @ v
        v /= np.linalg.norm(v)
    return rayleigh(A, v), v

lam, v = power_iteration(C)
print(round(lam, 6))                                  # 3.414214

def inverse_iteration(A, mu, steps=20):
    v = np.ones(len(A)) + np.arange(len(A)) * 0.1
    for _ in range(steps):
        v = np.linalg.solve(A - mu * np.eye(len(A)), v)
        v /= np.linalg.norm(v)
    return rayleigh(A, v)

print(round(inverse_iteration(C, 0.5), 6), round(inverse_iteration(C, 1.9), 6))
# 0.585786 2.0

lam2, _ = power_iteration(C - lam * np.outer(v, v))   # deflation
print(round(lam2, 6))                                 # 2.0

Ak = C.copy()
for _ in range(60):
    Q, R = np.linalg.qr(Ak)
    Ak = R @ Q
print(np.round(np.diag(Ak), 6))                       # [3.414214 2.       0.585786]

x = np.array([1.0, 0.0, 0.0])                         # Rayleigh quotient iteration
mu = 3.0
for k in range(4):
    x = np.linalg.solve(C - mu * np.eye(3), x); x /= np.linalg.norm(x)
    mu = rayleigh(C, x)
    print(k, f"{np.min(np.abs(mu - np.array([2 - 2**0.5, 2, 2 + 2**0.5]))):.1e}")
    if np.min(np.abs(mu - np.array([2 - 2**0.5, 2, 2 + 2**0.5]))) < 1e-12:
        break

# %% [markdown]
# ## Lab 4: Gershgorin discs and repeated application

# %%
G = np.array([[4.0, 1, 0], [1, 0, 0.5], [0, 0.5, -3]])
radius = np.abs(G).sum(axis=1) - np.abs(np.diag(G))
for c, r, lam in zip(np.diag(G), radius, sorted(np.linalg.eigvalsh(G), reverse=True)):
    print(f"[{c - r:5.1f}, {c + r:5.1f}] contains {lam:.3f}")

rng = np.random.default_rng(1)
W = rng.standard_normal((50, 50))
W /= np.max(np.abs(np.linalg.eigvals(W)))             # spectral radius 1
for rho in (0.9, 1.0, 1.1):
    h = np.ones(50)
    for _ in range(100):
        h = rho * W @ h
    print(rho, f"{np.linalg.norm(h):.1e}")

# %% [markdown]
# ## Lab 5: PageRank

# %%
def pagerank(links, n, alpha=0.85, tol=1e-10):
    """links[j] lists the pages that page j links to (pages are 0, ..., n-1)."""
    pi = np.full(n, 1.0 / n)
    for it in range(1, 1000):
        new = np.zeros(n)
        for j in range(n):
            out = links.get(j, [])
            if out:
                new[out] += pi[j] / len(out)
            else:
                new += pi[j] / n                  # dangling page
        new = alpha * new + (1 - alpha) / n
        if np.abs(new - pi).sum() < tol:
            return new, it
        pi = new
    return pi, it

web = {0: [1, 2], 1: [2], 2: [0], 3: [2]}
pi, it = pagerank(web, 4)
print(np.round(pi, 3), round(float(pi.sum()), 6))     # [0.373 0.196 0.394 0.038] 1.0

M = np.array([[0, 0, 1, 0], [.5, 0, 0, 0], [.5, 1, 0, 1], [0, 0, 0, 0]])
Gm = 0.85 * M + 0.15 / 4
mags = np.sort(np.abs(np.linalg.eigvals(Gm)))[::-1]
print(np.round(mags, 3), bool(mags[1] <= 0.85 + 1e-9))

# %% [markdown]
# ## Lab 6: Spectral clustering

# %%
rng = np.random.default_rng(2)
angle = np.linspace(0, 2 * np.pi, 100, endpoint=False)
ring = np.column_stack([np.cos(angle), np.sin(angle)])
pts = np.vstack([ring, 3 * ring]) + 0.03 * rng.standard_normal((200, 2))
truth = np.repeat([0, 1], 100)

dist = np.linalg.norm(pts[:, None] - pts[None], axis=2)
W = np.exp(-dist ** 2 / (2 * 0.3 ** 2))
np.fill_diagonal(W, 0.0)
d = W.sum(axis=1)
L_sym = np.eye(200) - W / np.sqrt(np.outer(d, d))     # normalized Laplacian
w, U = np.linalg.eigh(L_sym)
print(np.round(w[:4], 4))                             # two values near zero

E = U[:, :2]
E = E / np.linalg.norm(E, axis=1, keepdims=True)
labels = (E @ E[0] < 0.5).astype(int)                 # two groups of directions
print(np.mean(labels == truth))                       # 1.0
