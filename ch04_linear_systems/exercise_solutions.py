# %% [markdown]
# # Chapter 4: Solutions to the Lab Exercises (L1 to L6)
# Try each exercise yourself before reading the solution.

# %%
import os
import time
from fractions import Fraction
from math import lcm
import numpy as np
import matplotlib
matplotlib.use("Agg")          # remove this line in a notebook to show plots inline
import matplotlib.pyplot as plt

# %% [markdown]
# Helper functions from the Code Lab (repeated so that this file runs on its own).

# %%
def gaussian_solve(A, b):
    """Gaussian elimination with partial pivoting; the elimination step is vectorized."""
    M = np.column_stack([np.asarray(A, dtype=float), np.asarray(b, dtype=float)])
    n = len(M)
    for k in range(n):
        p = k + np.argmax(np.abs(M[k:, k]))
        if M[p, k] == 0:
            raise ValueError("singular matrix")
        if p != k:
            M[[k, p]] = M[[p, k]]
        M[k + 1:, k:] -= np.outer(M[k + 1:, k] / M[k, k], M[k, k:])
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (M[i, -1] - M[i, i + 1:n] @ x[i + 1:]) / M[i, i]
    return x

def rref(M):
    M = [[Fraction(x) for x in row] for row in M]
    m, n = len(M), len(M[0])
    pivots, r = [], 0
    for c in range(n):
        if r == m:
            break
        p = next((i for i in range(r, m) if M[i][c] != 0), None)
        if p is None:
            continue
        M[r], M[p] = M[p], M[r]
        M[r] = [x / M[r][c] for x in M[r]]
        for i in range(m):
            if i != r and M[i][c] != 0:
                f = M[i][c]
                M[i] = [a - f * b for a, b in zip(M[i], M[r])]
        pivots.append(c)
        r += 1
    return M, pivots

def solve_general(A, b):
    n = len(A[0])
    R, piv = rref([list(row) + [bi] for row, bi in zip(A, b)])
    if n in piv:
        return None
    free = [j for j in range(n) if j not in piv]
    xp = [Fraction(0)] * n
    for row, c in zip(R, piv):
        xp[c] = row[n]
    basis = []
    for f in free:
        v = [Fraction(0)] * n
        v[f] = Fraction(1)
        for row, c in zip(R, piv):
            v[c] = -row[f]
        basis.append(v)
    return xp, basis

# %% [markdown]
# ## L1: solve the three systems of the chapter and check the residuals

# %%
systems = {
    "graphing":     ([[-2, 1], [1, 1]],  [1, 4],   (1, 3)),
    "substitution": ([[-3, 1], [2, 1]],  [-2, 10], (2.4, 5.2)),
    "elimination":  ([[3, 2], [5, -2]],  [16, 4],  (2.5, 4.25)),
}
for name, (A, b, expected) in systems.items():
    A = np.array(A, dtype=float); b = np.array(b, dtype=float)
    x = np.linalg.solve(A, b)
    print(f"{name:13s}", x, "residual", np.linalg.norm(A @ x - b), np.allclose(x, expected))

# %% [markdown]
# ## L2: elimination against np.linalg.solve on random systems

# %%
rng = np.random.default_rng(0)
worst = 0.0
for _ in range(100):
    n = int(rng.integers(2, 60))
    A = rng.standard_normal((n, n)); b = rng.standard_normal(n)
    worst = max(worst, np.linalg.norm(gaussian_solve(A, b) - np.linalg.solve(A, b)))
print(f"largest difference over 100 random systems: {worst:.1e}")   # tiny: about 1e-10 or smaller

# %% [markdown]
# ## L3: classify_system, using ranks

# %%
def classify_system(A, b):
    A = np.asarray(A, dtype=float); b = np.asarray(b, dtype=float)
    rA = np.linalg.matrix_rank(A)
    rAb = np.linalg.matrix_rank(np.column_stack([A, b]))
    if rA < rAb:
        return "none"
    return "unique" if rA == A.shape[1] else "infinite"

tests = [
    ([[1, 1, 1], [2, 1, -1], [1, -1, 2]], [6, 1, 5]),    # unique
    ([[1, 2, 1], [2, 4, 3]], [4, 9]),                    # infinite (one free variable)
    ([[1, 1], [2, 2]], [2, 5]),                          # none
    ([[1, 2], [3, 4], [5, 6]], [1, 2, 3]),               # tall, consistent: unique
    ([[1, 2], [3, 4], [5, 6]], [1, 2, 4]),               # tall, inconsistent: none
]
print([classify_system(A, b) for A, b in tests])
# ['unique', 'infinite', 'none', 'unique', 'none']

# %% [markdown]
# ## L4: how the time of elimination grows with n

# %%
sizes = [100, 200, 400, 800, 1600]
t_mine, t_lib = [], []
for n in sizes:
    A = rng.standard_normal((n, n)); b = rng.standard_normal(n)
    t0 = time.perf_counter(); gaussian_solve(A, b);   t1 = time.perf_counter()
    np.linalg.solve(A, b);                            t2 = time.perf_counter()
    t_mine.append(t1 - t0); t_lib.append(t2 - t1)
    print(n, f"mine {t_mine[-1]:.3f} s   numpy {t_lib[-1]:.4f} s")
slope = np.polyfit(np.log(sizes[1:]), np.log(t_mine[1:]), 1)[0]
print(f"fitted slope of my solver = {slope:.2f}   (operation count: 2n^3/3)")

fig, ax = plt.subplots(figsize=(5, 4))
ax.loglog(sizes, t_mine, "o-", label="my elimination")
ax.loglog(sizes, t_lib, "s-", label="np.linalg.solve")
ax.set_xlabel("n"); ax.set_ylabel("seconds"); ax.legend(); ax.grid(alpha=0.3)
os.makedirs("figures", exist_ok=True)
fig.savefig("figures/ch04_elimination_time.png", dpi=150, bbox_inches="tight")

# %% [markdown]
# ## L5: draw the three kinds of 2 x 2 systems

# %%
x = np.linspace(-1, 4, 100)
cases = [("one solution",   (2 * x + 1, -x + 4)),
         ("no solution",    (2 * x + 3, 2 * x - 1)),
         ("many solutions", (2 * x + 3, (4 * x + 6) / 2))]
fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
for ax, (title, (y1, y2)) in zip(axes, cases):
    ax.plot(x, y1, color="tab:blue", lw=3)
    ax.plot(x, y2, color="tab:red", lw=1.5, ls="--")
    ax.set_title(title); ax.set_ylim(-2, 8); ax.grid(alpha=0.3)
axes[0].plot([1], [3], "ko")
fig.savefig("figures/ch04_three_cases.png", dpi=150, bbox_inches="tight")

# %% [markdown]
# ## L6 (challenge): balancing a chemical equation with a null space
# aC2H6 + bO2 -> cCO2 + dH2O. Count atoms: C: 2a = c, H: 6a = 2d, O: 2b = 2c + d.
# Move everything to one side: the columns of A are the species, with the products negated.

# %%
A = [[2, 0, -1, 0],      # carbon
     [6, 0, 0, -2],      # hydrogen
     [0, 2, -2, -1]]     # oxygen
xp, basis = solve_general(A, [0, 0, 0])
v = basis[0]
scale = lcm(*[x.denominator for x in v])
coeffs = [int(x * scale) for x in v]
print(len(basis), coeffs)                              # 1 [2, 7, 4, 6]  : 2 C2H6 + 7 O2 -> 4 CO2 + 6 H2O
