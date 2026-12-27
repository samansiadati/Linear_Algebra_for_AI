# %% [markdown]
# # Linear Algebra for AI: Chapter 4, Systems of Linear Equations
# ## Code Lab
#
# Companion code for Chapter 4. Requires Python 3.10+ and NumPy.
# Type the examples yourself, change them, and try to predict each output before you run the code.

# %%
from fractions import Fraction
import numpy as np

# %% [markdown]
# ## Lab 1: Solving small systems and classifying them

# %%
# y = 2x + 1 and y = -x + 4, written as  -2x + y = 1  and  x + y = 4
A = np.array([[-2.0, 1.0], [1.0, 1.0]]); b = np.array([1.0, 4.0])
print(np.linalg.solve(A, b))                      # [1. 3.]

# y = 3x - 2 and 2x + y = 10
A = np.array([[-3.0, 1.0], [2.0, 1.0]]); b = np.array([-2.0, 10.0])
print(np.linalg.solve(A, b))                      # [2.4 5.2]   = (12/5, 26/5)

# 3x + 2y = 16 and 5x - 2y = 4
A = np.array([[3.0, 2.0], [5.0, -2.0]]); b = np.array([16.0, 4.0])
print(np.linalg.solve(A, b))                      # [2.5  4.25]

# %% [markdown]
# Parallel lines and coincident lines both make the coefficient matrix singular. The ranks tell them apart.

# %%
def classify(A, b):
    A = np.asarray(A, dtype=float); b = np.asarray(b, dtype=float)
    rA = np.linalg.matrix_rank(A)
    rAb = np.linalg.matrix_rank(np.column_stack([A, b]))
    if rA < rAb:
        return "no solution"
    if rA == A.shape[1]:
        return "unique solution"
    return f"infinitely many solutions ({A.shape[1] - rA} free)"

parallel   = ([[-2, 1], [-2, 1]], [3, -1])         # y = 2x + 3  and  y = 2x - 1
coincident = ([[-2, 1], [-4, 2]], [3, 6])          # y = 2x + 3  and  2y = 4x + 6
for name, (A, b) in {"crossing": ([[-2, 1], [1, 1]], [1, 4]),
                     "parallel": parallel, "coincident": coincident}.items():
    print(f"{name:10s}", classify(A, b))
# crossing   unique solution
# parallel   no solution
# coincident infinitely many solutions (1 free)

try:
    np.linalg.solve(np.array(parallel[0], dtype=float), np.array(parallel[1], dtype=float))
except np.linalg.LinAlgError as err:
    print("LinAlgError:", err)                    # Singular matrix

# %% [markdown]
# ## Lab 2: Gaussian elimination from scratch

# %%
def gaussian_solve(A, b, partial=True, verbose=False):
    """Solve Ax = b by forward elimination and back substitution.
    partial=True : swap in the largest entry of the column (partial pivoting).
    partial=False: swap only when the pivot is exactly zero."""
    M = np.column_stack([np.asarray(A, dtype=float), np.asarray(b, dtype=float)])
    n = len(M)
    for k in range(n):
        p = k + np.argmax(np.abs(M[k:, k])) if partial else k
        if not partial and M[k, k] == 0:
            p = k + np.flatnonzero(M[k:, k])[0]
        if M[p, k] == 0:
            raise ValueError("singular matrix")
        if p != k:
            M[[k, p]] = M[[p, k]]                              # row swap
        M[k + 1:, k:] -= np.outer(M[k + 1:, k] / M[k, k], M[k, k:])   # eliminate below the pivot
        if verbose:
            print(f"after column {k}:\n{M}\n")
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):                              # back substitution
        x[i] = (M[i, -1] - M[i, i + 1:n] @ x[i + 1:]) / M[i, i]
    return x

A3 = np.array([[1, 1, 1], [2, 1, -1], [1, -1, 2]], dtype=float)
b3 = np.array([6, 1, 5], dtype=float)
print(gaussian_solve(A3, b3, partial=False, verbose=True))      # [1. 2. 3.]

rng = np.random.default_rng(0)
A = rng.standard_normal((50, 50)); b = rng.standard_normal(50)
print(np.allclose(gaussian_solve(A, b), np.linalg.solve(A, b))) # True

# %% [markdown]
# A zero pivot needs a row swap, and a tiny pivot is dangerous even when it is not zero.

# %%
print(gaussian_solve([[0, 2], [1, 1]], [4, 3]))                 # [1. 2.]   (rows swapped)

A = [[1e-20, 1.0], [1.0, 1.0]]; b = [1.0, 2.0]                  # the exact solution is about (1, 1)
print(gaussian_solve(A, b, partial=False))                      # [0. 1.]   wrong!
print(gaussian_solve(A, b, partial=True))                       # [1. 1.]   correct

# %% [markdown]
# Exact reduced row echelon form with fractions, and the full solution of a system.

# %%
def rref(M):
    """Reduced row echelon form with exact arithmetic. Returns (matrix, pivot columns)."""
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
    """None if there is no solution; otherwise (particular solution, null-space basis)."""
    n = len(A[0])
    R, piv = rref([list(row) + [bi] for row, bi in zip(A, b)])
    if n in piv:                                   # a pivot in the last column means 0 = 1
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

R, piv = rref([[1, 2, 1, 4], [2, 4, 3, 9]])
print(np.array(R, dtype=float), piv)               # [[1. 2. 0. 3.] [0. 0. 1. 1.]] [0, 2]

xp, basis = solve_general([[1, 2, 1], [2, 4, 3]], [4, 9])
print([str(x) for x in xp], [[str(x) for x in v] for v in basis])
# ['3', '0', '1'] [['-2', '1', '0']]   :  x = (3, 0, 1) + t (-2, 1, 0)
print(solve_general([[1, 1], [2, 2]], [2, 5]))     # None : the system is inconsistent

# %% [markdown]
# ## Lab 3: Null space, general solutions, and the four subspaces

# %%
def null_space_svd(A, tol=1e-10):
    """Orthonormal basis (as columns) of the null space, computed with the SVD (Chapter 12)."""
    A = np.asarray(A, dtype=float)
    _, s, Vt = np.linalg.svd(A)
    rank = int((s > tol * s.max()).sum())
    return Vt[rank:].T

A = np.array([[1.0, 2.0, 1.0], [2.0, 4.0, 3.0]])
N = null_space_svd(A)
print(N.shape, np.allclose(A @ N, 0))              # (3, 1) True
print(np.round(N[:, 0] / N[1, 0], 6))              # [-2.  1.  0.]  the same direction as before

# every solution of Ax = b is a particular solution plus a null-space vector
xp = np.array([3.0, 0.0, 1.0]); b = np.array([4.0, 9.0])
for t in (-2.0, 0.0, 5.0):
    print(t, np.allclose(A @ (xp + t * np.array([-2.0, 1.0, 0.0])), b))   # True True True

# the plane x + y + z = 0 of Chapter 2 is the null space of a 1 x 3 matrix
print(null_space_svd(np.array([[1.0, 1.0, 1.0]])).shape)                  # (3, 2)

# %% [markdown]
# Rank-nullity and the dimensions of the four subspaces for a 4 x 6 matrix of rank 3.

# %%
rng = np.random.default_rng(0)
A = rng.standard_normal((4, 3)) @ rng.standard_normal((3, 6))
r = np.linalg.matrix_rank(A)
print(A.shape, "rank", r)                                          # (4, 6) rank 3
print("dim null space      :", null_space_svd(A).shape[1], "= n - r =", 6 - r)     # 3 = 3
print("dim left null space :", null_space_svd(A.T).shape[1], "= m - r =", 4 - r)   # 1 = 1
print("rank of A^T         :", np.linalg.matrix_rank(A.T))                          # 3 : row rank = column rank

# %% [markdown]
# Three vectors in the plane are dependent, and the dummy-variable trap of Chapter 2 is a null-space vector.

# %%
V = rng.standard_normal((2, 3))                    # three vectors in R^2 as columns
c = null_space_svd(V)[:, 0]
print(np.allclose(V @ c, 0), np.any(c != 0))       # True True : a nontrivial dependency

X = np.array([[1, 1, 0, 0], [1, 0, 1, 0], [1, 0, 0, 1], [1, 1, 0, 0]], dtype=float)
n0 = null_space_svd(X)[:, 0]
print(np.round(n0 / n0[0], 6))                     # [ 1. -1. -1. -1.]

# %% [markdown]
# ## Lab 4: Linear systems in AI

# %%
# Normal equations X^T X w = X^T y for the line fitted to (1,2), (2,3), (3,5)
X = np.array([[1.0, 1.0], [1.0, 2.0], [1.0, 3.0]]); y = np.array([2.0, 3.0, 5.0])
print(X.T @ X, X.T @ y)                            # [[ 3.  6.] [ 6. 14.]] [10. 23.]
w = np.linalg.solve(X.T @ X, X.T @ y)
print(np.round(w, 4), np.allclose(w, np.linalg.lstsq(X, y, rcond=None)[0]))   # [0.3333 1.5 ] True

# Polynomial interpolation: a + b x + c x^2 through (0,1), (1,3), (2,7)
xs = np.array([0.0, 1.0, 2.0]); ys = np.array([1.0, 3.0, 7.0])
Vd = np.vander(xs, increasing=True)                # columns 1, x, x^2
print(Vd)                                          # [[1. 0. 0.] [1. 1. 1.] [1. 2. 4.]]
print(np.linalg.solve(Vd, ys))                     # [1. 1. 1.]  : y = 1 + x + x^2

# %% [markdown]
# A Bellman equation V = r + gamma P V is the linear system (I - gamma P) V = r.
# A stationary distribution pi P = pi is a null-space problem.

# %%
P = np.array([[0.5, 0.5], [0.2, 0.8]]); r = np.array([1.0, 0.0]); gamma = 0.9
V = np.linalg.solve(np.eye(2) - gamma * P, r)
print(np.round(V, 4), np.allclose(V, r + gamma * P @ V))          # [3.8356 2.4658] True

P = np.array([[0.9, 0.1], [0.5, 0.5]])
N = null_space_svd(P.T - np.eye(2))                # solve (P^T - I) pi = 0
pi = N[:, 0] / N[:, 0].sum()                       # scale so that the entries add up to 1
print(np.round(pi, 4), np.allclose(pi @ P, pi))    # [0.8333 0.1667] True

# %% [markdown]
# Nearly singular systems are fragile: a tiny change in b moves the solution a lot.

# %%
A = np.array([[1.0, 1.0], [1.0, 1.0001]])
print(np.linalg.solve(A, [2.0, 2.0001]))           # [1. 1.]
print(np.linalg.solve(A, [2.0, 2.0002]))           # [0. 2.]   b changed by 0.0001, x changed by 1
print(f"condition number: {np.linalg.cond(A):.0f}")

# %% [markdown]
# More unknowns than equations: infinitely many solutions. The null space is the set of changes that leave every prediction unchanged.

# %%
rng = np.random.default_rng(1)
A = rng.standard_normal((2, 4)); b = np.array([1.0, 2.0])
x_min = np.linalg.lstsq(A, b, rcond=None)[0]       # the solution of smallest length
N = null_space_svd(A)
x_other = x_min + 3.0 * N[:, 0]
print(N.shape)                                                               # (4, 2)
print(np.allclose(A @ x_min, b), np.allclose(A @ x_other, b))                # True True
print(np.linalg.norm(x_min) < np.linalg.norm(x_other))                       # True : x_min is the shortest
