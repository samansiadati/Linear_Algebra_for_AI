# %% [markdown]
# # Linear Algebra for AI: Chapter 6, Norms, Inner Products, and Distances
# ## Code Lab
# 
# Companion code for Chapter 6. Requires Python 3.10+ and NumPy.
# Type the examples yourself, change them, and try to predict each output before you run the code.

# %%
import numpy as np

# %% [markdown]
# ## Lab 1: Norms

# %%
x = np.array([3.0, -4.0])
for p in (1, 2, np.inf):
    print(p, float(np.linalg.norm(x, p)))
# 1 7.0
# 2 5.0
# inf 4.0

def lp_norm(x, p):
    return float(np.sum(np.abs(x) ** p) ** (1 / p))

for p in (1, 2, 4, 10, 100):
    print(p, round(lp_norm(x, p), 4))             # decreases towards 4

# p = 1/2 breaks the triangle inequality
a, b = np.array([1.0, 0.0]), np.array([0.0, 1.0])
print(lp_norm(a + b, 0.5), lp_norm(a, 0.5) + lp_norm(b, 0.5))    # 4.0 2.0

# %% [markdown]
# ## Lab 2: Angles and cosine similarity

# %%
def cosine(x, y):
    return float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y)))

u = np.array([1.0, 2.0, 2.0]); v = np.array([2.0, 0.0, 1.0])
c = cosine(u, v)
print(round(c, 4), round(float(np.degrees(np.arccos(np.clip(c, -1, 1)))), 1))   # 0.5963 53.4

q  = np.array([1.0, 1.0, 0.0])
d1 = np.array([10.0, 10.0, 1.0])
d2 = np.array([1.0, 0.0, 1.0])
for name, d in (("d1", d1), ("d2", d2)):
    print(name, round(float(np.linalg.norm(q - d)), 3), round(cosine(q, d), 3))
# d1 12.767 0.998
# d2 1.414 0.5

# correlation is the cosine similarity of centred vectors
rng = np.random.default_rng(0)
s = rng.standard_normal(100); t = 0.6 * s + rng.standard_normal(100)
print(np.isclose(cosine(s - s.mean(), t - t.mean()), np.corrcoef(s, t)[0, 1]))  # True

# %% [markdown]
# ## Lab 3: Metrics and matrix norms

# %%
def cos_dist(x, y):
    return 1 - cosine(x, y)

a, b, c = np.array([1.0, 0.0]), np.array([1.0, 1.0]), np.array([0.0, 1.0])
print(round(cos_dist(a, c), 3), round(cos_dist(a, b) + cos_dist(b, c), 3))   # 1.0 0.586

# the nearest neighbour depends on the norm
query = np.zeros(2)
points = {"p": np.array([3.0, 3.0]), "r": np.array([0.0, 5.0])}
for p in (1, 2, np.inf):
    best = min(points, key=lambda k: np.linalg.norm(points[k] - query, p))
    print(p, best)
# 1 r
# 2 p
# inf p

Sigma = np.array([[4.0, 2.0], [2.0, 3.0]])
def mahalanobis(x, y):
    d = x - y
    return float(np.sqrt(d @ np.linalg.solve(Sigma, d)))

for pt in ([2.0, 1.0], [2.0, -2.0]):
    print(round(mahalanobis(np.array(pt), np.zeros(2)), 3))     # 1.0  then  2.345

A = np.array([[1.0, -2.0], [3.0, 4.0]])
for kind in (1, np.inf, "fro", 2):
    print(kind, round(float(np.linalg.norm(A, kind)), 3))
# 1 6.0
# inf 7.0
# fro 5.477
# 2 5.117

# %% [markdown]
# ## Lab 4: Norms in AI
# Loss functions, regularization, and gradient clipping.

# %%
data = np.array([1.0, 2.0, 3.0, 4.0, 100.0])
grid = np.linspace(0, 100, 100001)
sq  = [np.sum((data - c) ** 2) for c in grid[::100]]
ab  = [np.sum(np.abs(data - c)) for c in grid[::100]]
print(float(grid[::100][np.argmin(sq)]), float(grid[::100][np.argmin(ab)]))   # 22.0 3.0

a = np.array([3.0, 0.5, -1.5]); lam = 1.0
lasso = np.sign(a) * np.maximum(np.abs(a) - lam, 0)
ridge = a / (1 + lam)
print(lasso + 0.0)                                # [ 2.   0.  -0.5]
print(ridge)                                      # [ 1.5   0.25 -0.75]

def clip(g, tau):
    size = np.linalg.norm(g)
    return g if size <= tau else g * (tau / size)

print(clip(np.array([3.0, 4.0]), 1.0))            # [0.6 0.8]

# %% [markdown]
# Distances concentrate as the dimension grows.

# %%
rng = np.random.default_rng(0)
for d in (2, 10, 100, 1000):
    X = rng.random((1000, d))
    dist = np.linalg.norm(X - rng.random(d), axis=1)
    print(d, round(float((dist.max() - dist.min()) / dist.min()), 2))
