# %% [markdown]
# # Chapter 16: Solutions to the Lab Exercises (L1 to L6)
# Try each exercise yourself before reading the solution.

# %%
import os
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")          # remove this line in a notebook to show plots inline
import matplotlib.pyplot as plt

os.makedirs("figures", exist_ok=True)
rng = np.random.default_rng(0)

def unfold(T, n):
    return np.moveaxis(T, n, 0).reshape(T.shape[n], -1)

def khatri_rao(B, C):
    return np.einsum("jr,kr->jkr", B, C).reshape(-1, B.shape[1])

def cp_step(T, F):
    for n in range(3):
        B, C = [F[m] for m in range(3) if m != n]
        F[n] = unfold(T, n) @ khatri_rao(B, C) @ np.linalg.pinv((B.T @ B) * (C.T @ C))
    return F

def rel_error(T, F):
    return np.linalg.norm(T - np.einsum("ir,jr,kr->ijk", *F)) / np.linalg.norm(T)

# %% [markdown]
# ## L1: five operations with einsum

# %%
A, B = rng.standard_normal((4, 4)), rng.standard_normal((4, 4))
pairs = {"matrix product": (np.einsum("ij,jk->ik", A, B), A @ B),
         "trace of product": (np.einsum("ij,ji->", A, B), np.trace(A @ B)),
         "diagonal": (np.einsum("ii->i", A), np.diag(A)),
         "A^T B": (np.einsum("ki,kj->ij", A, B), A.T @ B),
         "squared row norms": (np.einsum("ij,ij->i", A, A), (A ** 2).sum(1))}
for name, (x, y) in pairs.items():
    print(f"{name:18s}", np.allclose(x, y))

# %% [markdown]
# ## L2: singular values of the unfoldings

# %%
T = np.einsum("pqr,ip,jq,kr->ijk", rng.standard_normal((2, 3, 4)), rng.standard_normal((20, 2)),
              rng.standard_normal((20, 3)), rng.standard_normal((20, 4)))
T += 0.1 * rng.standard_normal(T.shape)
fig, ax = plt.subplots(figsize=(5.5, 4))
for n in range(3):
    ax.semilogy(np.linalg.svd(unfold(T, n), compute_uv=False), "o-", label=f"mode {n}", ms=4)
ax.set_xlabel("index"); ax.legend(); ax.grid(alpha=0.3)
fig.savefig("figures/ch16_unfoldings.png", dpi=150, bbox_inches="tight")

# %% [markdown]
# ## L3: CP against Tucker, by number of parameters

# %%
grid = np.linspace(0, 1, 20)
X, Y, Z = np.meshgrid(grid, grid, grid, indexing="ij")
T = 1.0 / (1.0 + X + 2 * Y + 3 * Z)
cp_points, tucker_points = [], []
for R in range(1, 6):
    best = np.inf
    for seed in range(3):
        g = np.random.default_rng(seed)
        F = [g.standard_normal((20, R)) for _ in range(3)]
        for _ in range(200):
            F = cp_step(T, F)
        best = min(best, rel_error(T, F))
    cp_points.append((R * 60, best))
    U = [np.linalg.svd(unfold(T, n))[0][:, :R] for n in range(3)]
    core = np.einsum("ijk,ip,jq,kr->pqr", T, *U)
    approx = np.einsum("pqr,ip,jq,kr->ijk", core, *U)
    tucker_points.append((R ** 3 + R * 60, np.linalg.norm(T - approx) / np.linalg.norm(T)))
fig, ax = plt.subplots(figsize=(5.5, 4))
ax.semilogy(*zip(*cp_points), "o-", label="CP")
ax.semilogy(*zip(*tucker_points), "s-", label="Tucker (HOSVD)")
ax.set_xlabel("parameters"); ax.set_ylabel("relative error"); ax.legend(); ax.grid(alpha=0.3)
fig.savefig("figures/ch16_cp_tucker.png", dpi=150, bbox_inches="tight")

# %% [markdown]
# ## L4: contraction order

# %%
A, B, C = rng.standard_normal((50, 3000)), rng.standard_normal((3000, 50)), rng.standard_normal((50, 3000))
for name, f in (("(AB)C", lambda: (A @ B) @ C), ("A(BC)", lambda: A @ (B @ C))):
    start = time.perf_counter(); f()
    print(f"{name}: {time.perf_counter() - start:.4f} s")

# %% [markdown]
# ## L5: a best approximation that does not exist

# %%
e = np.eye(2)
def outer(a, b, c):
    return np.einsum("i,j,k->ijk", a, b, c)
W = outer(e[0], e[0], e[1]) + outer(e[0], e[1], e[0]) + outer(e[1], e[0], e[0])
F = [rng.standard_normal((2, 2)) for _ in range(3)]
for step in range(1, 10001):
    F = cp_step(W, F)
    if step in (10, 100, 1000, 10000):
        size = np.prod([np.linalg.norm(M[:, 0]) for M in F])
        print(f"step {step:5d}: error {rel_error(W, F):.1e}   size of the first term {size:.1f}")
# The error keeps creeping down while the two terms grow and nearly cancel.

# %% [markdown]
# ## L6 (challenge): tensor train of a smooth function

# %%
def tt_compress(T, max_rank):
    cores, rank, rest = [], 1, T
    for size in T.shape[:-1]:
        U, s, Vt = np.linalg.svd(rest.reshape(rank * size, -1), full_matrices=False)
        keep = min(max_rank, len(s))
        cores.append(U[:, :keep].reshape(rank, size, keep))
        rest = s[:keep, None] * Vt[:keep]
        rank = keep
    cores.append(rest.reshape(rank, T.shape[-1], 1))
    return cores

def tt_full(cores):
    out = cores[0]
    for G in cores[1:]:
        out = np.tensordot(out, G, axes=(-1, 0))
    return out[0, ..., 0]

grid = np.linspace(0, 1, 8)
T = 1.0 / (1.0 + sum(np.meshgrid(*[grid] * 6, indexing="ij")))
for r in (1, 2, 3, 4, 5):
    cores = tt_compress(T, r)
    err = np.linalg.norm(T - tt_full(cores)) / np.linalg.norm(T)
    print(f"rank {r}: {sum(G.size for G in cores):4d} numbers of {T.size}, error {err:.1e}")
