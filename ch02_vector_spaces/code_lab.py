# %% [markdown]
# # Linear Algebra for AI: Chapter 2, Vector Spaces, Span, and Basis
# ## Code Lab
#
# Companion code for Chapter 2. Requires Python 3.10+ and NumPy.
# Type the examples yourself, change them, and try to predict each output before you run the code.

# %%
import numpy as np

# %% [markdown]
# ## Lab 1: Span membership and the subspace test

# %%
def in_span(vectors, target):
    """Is `target` a linear combination of `vectors`? Returns (answer, coefficients)."""
    A = np.column_stack(vectors)                      # one vector per column
    coeffs, *_ = np.linalg.lstsq(A, np.asarray(target, dtype=float), rcond=None)
    return bool(np.allclose(A @ coeffs, target)), np.round(coeffs, 6)

v1 = np.array([1.0, 0.0, 1.0])
v2 = np.array([0.0, 1.0, 1.0])
print(in_span([v1, v2], [1.0, 2.0, 3.0]))     # (True, array([1., 2.]))
print(in_span([v1, v2], [1.0, 2.0, 4.0])[0])  # False

# %% [markdown]
# The plane x + y + z = 0 is a subspace; the line y = 2x + 1 is not.

# %%
rng = np.random.default_rng(0)
P = rng.standard_normal((2, 3))
P -= P.mean(axis=1, keepdims=True)             # every row now satisfies x + y + z = 0
p, q = P
print(np.isclose(p.sum(), 0),                  # p is in the plane
      np.isclose((p + q).sum(), 0),            # closed under addition
      np.isclose((-2.5 * p).sum(), 0))         # closed under scalar multiplication
# True True True

on_line = lambda pt: np.isclose(pt[1], 2 * pt[0] + 1)
a, b = np.array([0.0, 1.0]), np.array([1.0, 3.0])
print(on_line(a), on_line(b), on_line(a + b), on_line(0 * a))
# True True False False : not closed under addition, and the zero vector is missing

# %% [markdown]
# ## Lab 2: Linear independence and rank

# %%
V = np.column_stack([[1, 0, 1], [0, 1, 1], [1, 1, 2]]).astype(float)
print(np.linalg.matrix_rank(V))                       # 2  (third column = first + second)

U, s, Vt = np.linalg.svd(V)                           # singular values: see Chapter 12
print(np.round(s, 6))                                  # [3. 1. 0.]  one zero singular value: rank 2
n = Vt[-1]                                            # direction belonging to the zero singular value
n = n / n[0]
print(np.round(n, 6), np.allclose(V @ n, 0))          # [ 1.  1. -1.] True : v1 + v2 - v3 = 0

print(np.linalg.matrix_rank(np.column_stack([[1, 1], [1, -1]])))   # 2 : independent
print(np.linalg.matrix_rank(np.column_stack([[1, 2], [2, 4]])))    # 1 : dependent
rng = np.random.default_rng(0)
print(np.linalg.matrix_rank(rng.standard_normal((2, 3))))          # 2 : 3 vectors in R^2 are dependent

# %% [markdown]
# Rank is computed with a tolerance. A vector that is *almost* a combination of the others may or may not count.

# %%
V_near = V.copy()
V_near[:, 2] += 1e-12 * np.array([1.0, -1.0, 0.5])    # tiny perturbation of the third vector
print(np.linalg.matrix_rank(V_near))                  # 3 (default tolerance sees the tiny difference)
print(np.linalg.matrix_rank(V_near, tol=1e-8))        # 2 (looser tolerance ignores it)

# %% [markdown]
# ## Lab 3: Basis, coordinates, and extracting a basis

# %%
B = np.column_stack([[1.0, 1.0], [1.0, -1.0]])
v = np.array([4.0, 5.0])
print(np.linalg.solve(B, v))                          # [ 4.5 -0.5]

B2 = np.column_stack([[1.0, 0.0], [1.0, 1.0]])
print(np.linalg.solve(B2, v))                         # [-1.  5.]  same vector, other coordinates

try:
    np.linalg.solve(np.column_stack([[1.0, 2.0], [2.0, 4.0]]), v)
except np.linalg.LinAlgError as err:
    print("LinAlgError:", err)                        # dependent columns: no unique coordinates

# %% [markdown]
# A basis of the plane x + y + z = 0, and coordinates of a point inside it.

# %%
Bp = np.column_stack([[1.0, -1.0, 0.0], [0.0, 1.0, -1.0]])
pt = np.array([2.0, 3.0, -5.0])
c, *_ = np.linalg.lstsq(Bp, pt, rcond=None)
print(np.round(c, 6), np.allclose(Bp @ c, pt))        # [2. 5.] True

def independent_subset(vectors):
    """Indices of a maximal independent subset, chosen greedily from the left."""
    keep = []
    for i, vec in enumerate(vectors):
        trial = np.column_stack([vectors[j] for j in keep] + [vec])
        if np.linalg.matrix_rank(trial) > len(keep):
            keep.append(i)
    return keep

vecs = [np.array(t, dtype=float) for t in [(1, 0, 1), (0, 1, 1), (1, 1, 2), (2, 1, 3)]]
print(independent_subset(vecs))                       # [0, 1] : the span has dimension 2

# %% [markdown]
# ## Lab 4: Redundant features, the dummy-variable trap, and low-dimensional data

# %%
cats = ["A", "B", "C", "A"]
labels = ["A", "B", "C"]
onehot = np.array([[c == l for l in labels] for c in cats], dtype=float)
X = np.column_stack([np.ones(4), onehot])             # intercept + one-hot columns
print(X.shape, np.linalg.matrix_rank(X))              # (4, 4) 3 : rank-deficient

X_ok = X[:, [0, 2, 3]]                                # drop the column of category A
print(X_ok.shape, np.linalg.matrix_rank(X_ok))        # (4, 3) 3 : full column rank

y = np.array([10.0, 20.0, 30.0, 12.0])
beta = np.linalg.lstsq(X, y, rcond=None)[0]
shift = np.array([1.0, -1.0, -1.0, -1.0])             # intercept - A - B - C = 0
print(np.allclose(X @ shift, 0), np.allclose(X @ beta, X @ (beta + 5 * shift)))
# True True : different coefficients, identical predictions

# %% [markdown]
# The same area measured in two units gives dependent features.

# %%
rng = np.random.default_rng(1)
m2 = rng.uniform(50, 200, 100)
ft2 = 10.7639 * m2
F = np.column_stack([np.ones(100), m2, ft2])
print(np.linalg.matrix_rank(F))                       # 2 : three columns, only two independent

# %% [markdown]
# Data that lies close to a plane inside R^3 has two large singular values and one small one.

# %%
rng = np.random.default_rng(2)
basis = np.vstack([[1.0, 2.0, 0.0], [0.0, 1.0, 1.0]])
data = rng.standard_normal((200, 2)) @ basis + 0.01 * rng.standard_normal((200, 3))
s = np.linalg.svd(data, compute_uv=False)
print(np.round(s, 2))                                  # [35.1  14.14  0.15]: two large, one small (digits depend on the seed)
print(np.linalg.matrix_rank(data), np.linalg.matrix_rank(data, tol=1.0))   # 3 2

# %% [markdown]
# A decision boundary w.x + b = 0 is a subspace only when b = 0.

# %%
w = np.array([1.0, 1.0])
on_boundary = lambda x, b: np.isclose(w @ x + b, 0)
p1, p2 = np.array([1.0, -1.0]), np.array([2.0, -2.0])
print(on_boundary(p1, 0), on_boundary(p2, 0), on_boundary(p1 + p2, 0))     # True True True
q1, q2 = np.array([1.0, 0.0]), np.array([0.0, 1.0])
print(on_boundary(q1, -1), on_boundary(q2, -1), on_boundary(q1 + q2, -1))  # True True False
