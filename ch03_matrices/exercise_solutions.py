# %% [markdown]
# # Chapter 3: Solutions to the Lab Exercises (L1 to L6)
# Try each exercise yourself before reading the solution.

# %%
import os
import time
import itertools
import numpy as np
import matplotlib
matplotlib.use("Agg")          # remove this line in a notebook to show plots inline
import matplotlib.pyplot as plt

# %% [markdown]
# ## L1: matrix-vector product, row view and column view

# %%
def matvec_rows(A, x):
    return np.array([A[i] @ x for i in range(A.shape[0])])

def matvec_cols(A, x):
    return sum(x[j] * A[:, j] for j in range(A.shape[1]))

rng = np.random.default_rng(0)
A = rng.standard_normal((5, 3)); x = rng.standard_normal(3)
print(np.allclose(matvec_rows(A, x), A @ x), np.allclose(matvec_cols(A, x), A @ x))   # True True

# %% [markdown]
# ## L2: matrix product as a sum of outer products

# %%
def matmul_outer(A, B):
    return sum(np.outer(A[:, k], B[k]) for k in range(A.shape[1]))

A = rng.standard_normal((4, 6)); B = rng.standard_normal((6, 3))
print(np.allclose(matmul_outer(A, B), A @ B))                                          # True

# %% [markdown]
# ## L3: (AB)^T = B^T A^T and the symmetry of A^T A, on 1000 random cases

# %%
ok1 = ok2 = True
for _ in range(1000):
    m, n, p = rng.integers(1, 8, size=3)
    A = rng.standard_normal((m, n)); B = rng.standard_normal((n, p))
    ok1 &= np.allclose((A @ B).T, B.T @ A.T)
    ok2 &= np.allclose(A.T @ A, (A.T @ A).T)
print(ok1, ok2)                                                                         # True True

# %% [markdown]
# ## L4: permutation matrices

# %%
def permutation_matrix(perm):
    """Row i of P has its 1 in column perm[i], so (P x)[i] = x[perm[i]]."""
    n = len(perm)
    P = np.zeros((n, n), dtype=int)
    P[np.arange(n), perm] = 1
    return P

P = permutation_matrix([1, 2, 0])
print(P)                                           # [[0 1 0] [0 0 1] [1 0 0]]
x = np.array([10, 20, 30])
print(P @ x)                                       # [20 30 10]
A = np.arange(9).reshape(3, 3)
print((P @ A)[:, 0], A[[1, 2, 0], 0])              # left multiplication reorders the ROWS: [3 6 0] [3 6 0]
print((A @ P.T)[0], A[0, [1, 2, 0]])               # right multiplication by P^T reorders the COLUMNS: [1 2 0] [1 2 0]
print(np.array_equal(P.T @ P, np.eye(3, dtype=int)))   # True : P^T undoes P

# %% [markdown]
# ## L5: how the time of a product grows with n

# %%
sizes = [100, 200, 400, 800, 1600]
times = []
for n in sizes:
    A, B = rng.standard_normal((2, n, n))
    best = float("inf")
    for _ in range(3):                         # best of three runs
        t0 = time.perf_counter()
        A @ B
        best = min(best, time.perf_counter() - t0)
    times.append(best)
    print(n, f"{best:.4f} s")

slope = np.polyfit(np.log(sizes[1:]), np.log(times[1:]), 1)[0]
print(f"fitted slope (without the smallest size) = {slope:.2f}   (theory: 3)")

fig, ax = plt.subplots(figsize=(5, 4))
ax.loglog(sizes, times, "o-", label="measured")
ax.loglog(sizes, [times[2] * (n / sizes[2]) ** 3 for n in sizes], "--", label=r"$\propto n^3$")
ax.set_xlabel("n"); ax.set_ylabel("seconds for A @ B"); ax.legend(); ax.grid(alpha=0.3)
os.makedirs("figures", exist_ok=True)
fig.savefig("figures/ch03_matmul_time.png", dpi=150, bbox_inches="tight")

# %% [markdown]
# ## L6 (challenge): counting walks with matrix powers

# %%
Adj = np.array([[0, 1, 1, 0],
                [1, 0, 1, 0],
                [1, 1, 0, 1],
                [0, 0, 1, 0]])
walks3 = np.linalg.matrix_power(Adj, 3)

def brute_force_walks(Adj, length):
    n = Adj.shape[0]
    counts = np.zeros((n, n), dtype=int)
    for path in itertools.product(range(n), repeat=length + 1):
        if all(Adj[path[t], path[t + 1]] for t in range(length)):
            counts[path[0], path[-1]] += 1
    return counts

print(np.array_equal(walks3, brute_force_walks(Adj, 3)))                               # True
print(walks3)
