# %% [markdown]
# # Linear Algebra for AI: Chapter 1, Vectors and Vector Operations
# ## Code Lab
#
# Companion code for Chapter 1. Requires Python 3.10+ and NumPy.
# Type the examples yourself, change them, and try to predict each output before you run the code.

# %%
import timeit
import numpy as np

# %% [markdown]
# ## Lab 1: Vectors, addition, and linear combinations

# %%
u = np.array([3.0, 1.0])
v = np.array([1.0, 2.0])
print(u + v, u - v, 2 * u, 0.5 * v)  # [4. 3.] [ 2. -1.] [6. 2.] [0.5 1. ]
print([3, 1] + [1, 2])               # [3, 1, 1, 2]  (lists concatenate!)
print(u.shape, u.ndim, u.dtype)      # (2,) 1 float64

# Linear combination 2a + 3b with a = (2, 1), b = (-1, 3)
a, b = np.array([2.0, 1.0]), np.array([-1.0, 3.0])
print(2 * a + 3 * b)                 # [ 1. 11.]

# Vectors of different dimensions cannot be added...
try:
    print(np.array([1.0, 2.0, 3.0]) + np.array([1.0, 2.0]))
except ValueError as err:
    print("ValueError:", err)

# ...but beware: a length-1 array is silently "broadcast"
print(np.array([1.0, 2.0, 3.0]) + np.array([10.0]))   # [11. 12. 13.]

# %% [markdown]
# Testing the algebraic properties on random vectors, a mean vector, and coefficients of a linear combination.

# %%
rng = np.random.default_rng(0)
x, y, z = rng.standard_normal((3, 5))   # three random vectors in R^5
c, d = 2.0, -3.0

print(np.allclose(x + y, y + x),                    # commutative
      np.allclose((x + y) + z, x + (y + z)),        # associative
      np.allclose(c * (x + y), c * x + c * y),      # distributive (vectors)
      np.allclose((c + d) * x, c * x + d * x))      # distributive (scalars)
# True True True True

P = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 0.0]])  # three points, one per row
print(P.mean(axis=0))                               # [3. 2.]

# Coefficients c1, c2 with c1*(1,1) + c2*(1,-1) = (4,5)
A = np.column_stack([[1.0, 1.0], [1.0, -1.0]])      # columns are the building blocks
print(np.linalg.solve(A, [4.0, 5.0]))               # [ 4.5 -0.5]

# %% [markdown]
# ## Lab 2: Dot products, norms, and angles

# %%
def dot_loop(a, b):
    total = 0.0
    for p, q in zip(a, b):
        total += p * q
    return total

u = np.array([1.0, 2.0, 3.0])
v = np.array([4.0, -5.0, 6.0])
print(dot_loop(u, v), np.dot(u, v), u @ v)   # 12.0 12.0 12.0
print(u * v)                                 # [  4. -10.  18.]  elementwise!

w = np.array([3.0, 4.0])
print(np.linalg.norm(w))                     # 5.0
print(w / np.linalg.norm(w))                 # [0.6 0.8]

def angle_deg(a, b):
    cos = (a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))  # clip: rounding

print(round(angle_deg(np.array([4.0, 1.0]), np.array([1.0, 3.0])), 2))  # 57.53
print(angle_deg(np.array([1.0, 0.0]), np.array([0.0, 1.0])))            # 90.0
print(np.isclose(np.array([2.0, 1.0]) @ np.array([-1.0, 2.0]), 0))      # True

# %% [markdown]
# Speed comparison, Cauchy-Schwarz, and Pythagoras.

# %%
rng = np.random.default_rng(0)
a, b = rng.standard_normal(1_000_000), rng.standard_normal(1_000_000)
t_loop = timeit.timeit(lambda: dot_loop(a, b), number=3)
t_np = timeit.timeit(lambda: a @ b, number=3)
print(f"loop {t_loop:.3f} s, numpy {t_np:.5f} s")  # NumPy: orders of magnitude faster

# Cauchy-Schwarz on 1000 random pairs in R^5
ok = all(abs(p @ q) <= np.linalg.norm(p) * np.linalg.norm(q) + 1e-12
         for p, q in rng.standard_normal((1000, 2, 5)))
print(ok)                                           # True

# Pythagoras for orthogonal vectors
p, q = np.array([3.0, 0.0]), np.array([0.0, 4.0])
print(np.isclose(np.linalg.norm(p + q) ** 2,
                 np.linalg.norm(p) ** 2 + np.linalg.norm(q) ** 2))   # True

# %% [markdown]
# ## Lab 3: Cosine similarity, document search, and embeddings

# %%
def cosine(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        raise ValueError("cosine similarity is undefined for the zero vector")
    return float(a @ b / (na * nb))

docs = {"d1": [3, 1, 0], "d2": [6, 2, 0], "d3": [0, 1, 4]}
print(round(cosine(docs["d1"], docs["d2"]), 4))     # 1.0
print(round(cosine(docs["d1"], docs["d3"]), 4))     # 0.0767
print(round(cosine(docs["d2"], docs["d3"]), 4))     # 0.0767 (length is ignored)

d = {k: np.array(val, dtype=float) for k, val in docs.items()}
print(round(np.linalg.norm(d["d1"] - d["d2"]), 4))  # 3.1623
print(round(np.linalg.norm(d["d2"] - d["d3"]), 4))  # 7.2801

# Rank the documents for the query (0, 1, 3): mostly "fish"
query = np.array([0.0, 1.0, 3.0])
ranking = sorted(((k, round(cosine(query, val), 3)) for k, val in d.items()),
                 key=lambda t: t[1], reverse=True)
print(ranking)    # d3 first (0.997); d1 and d2 tie at 0.1

# %% [markdown]
# Toy embeddings: king - man + woman is approximately queen.

# %%
emb = {"king": [0.9, 0.9], "queen": [0.9, 0.1], "man": [0.1, 0.9],
       "woman": [0.1, 0.1], "apple": [0.0, 0.5]}

target = (np.array(emb["king"]) - np.array(emb["man"])
          + np.array(emb["woman"]))
print(np.round(target, 2))                           # [0.9 0.1]

candidates = [w for w in emb if w not in ("king", "man", "woman")]
best = max(candidates, key=lambda w: cosine(emb[w], target))
print(best)                                          # queen

# %% [markdown]
# ## Lab 4: Linear models, loss, gradient steps, and high dimensions

# %%
# Linear model: price = w . x + b
w = np.array([2.5, 10.0, -1.5]); b = 50.0
x = np.array([120.0, 3.0, 10.0])
print(w @ x + b)                                     # 365.0

# Preview of Chapter 3: many houses at once, one house per row
X = np.array([[120.0, 3.0, 10.0], [80.0, 2.0, 25.0]])
print(X @ w + b)                                     # [365.  232.5]

# Loss as the squared length of the error vector
y = np.array([3.0, -0.5, 2.0, 7.0]); yhat = np.array([2.5, 0.0, 2.0, 8.0])
e = y - yhat
print(e @ e, (e @ e) / len(e), np.mean(e ** 2))      # 1.5 0.375 0.375

# One gradient-descent step as a vector equation
w = np.array([2.0, -1.0]); g = np.array([4.0, -2.0]); eta = 0.1
print(w - eta * g)                                   # [ 1.6 -0.8]

# %% [markdown]
# Random vectors in high dimensions are nearly orthogonal: the average |cos| shrinks like 1/sqrt(n).

# %%
rng = np.random.default_rng(42)
for n in (2, 10, 100, 1000, 10000):
    A = rng.standard_normal((500, n))
    B = rng.standard_normal((500, n))
    cos = np.sum(A * B, axis=1) / (np.linalg.norm(A, axis=1)
                                   * np.linalg.norm(B, axis=1))
    print(n, round(np.mean(np.abs(cos)), 3))
# about 0.64, 0.26, 0.08, 0.025, 0.008 (digits depend on the seed)
