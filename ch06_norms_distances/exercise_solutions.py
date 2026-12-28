# %% [markdown]
# # Chapter 6: Solutions to the Lab Exercises (L1 to L6)
# Try each exercise yourself before reading the solution.

# %%
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")          # remove this line in a notebook to show plots inline
import matplotlib.pyplot as plt

os.makedirs("figures", exist_ok=True)

# %% [markdown]
# ## L1: unit balls of the L_p norms
# Every point on a unit circle is a direction divided by its own norm.

# %%
theta = np.linspace(0, 2 * np.pi, 1001)
circle = np.vstack([np.cos(theta), np.sin(theta)])
fig, ax = plt.subplots(figsize=(5, 5))
for p in (0.5, 1, 2, 4, np.inf):
    if p == np.inf:
        size = np.abs(circle).max(axis=0)
    else:
        size = (np.abs(circle) ** p).sum(axis=0) ** (1 / p)
    ax.plot(*(circle / size), label=f"p = {p}", ls="--" if p < 1 else "-")
ax.set_aspect("equal"); ax.grid(alpha=0.3); ax.legend(loc="upper right", fontsize=8)
fig.savefig("figures/ch06_unit_balls.png", dpi=150, bbox_inches="tight")
# Only p = 0.5 is not convex, so it is not a norm.

# %% [markdown]
# ## L2: the chain of norm inequalities

# %%
def chain(x):
    n = len(x)
    l1, l2, li = (np.linalg.norm(x, p) for p in (1, 2, np.inf))
    return np.array([li, l2, l1, np.sqrt(n) * l2, n * li])

rng = np.random.default_rng(0)
ok = all(np.all(np.diff(chain(rng.standard_normal(int(rng.integers(1, 20))))) >= -1e-9)
         for _ in range(1000))
print("all inequalities hold:", ok)
print(chain(np.array([1.0, 0.0, 0.0, 0.0])))   # first two are equalities: one nonzero entry
print(chain(np.array([1.0, 1.0, 1.0, 1.0])))   # last two are equalities: all entries equal size

# %% [markdown]
# ## L3: do the norms agree on the nearest neighbour?

# %%
rng = np.random.default_rng(1)
for d in (2, 100):
    X, Q = rng.random((200, d)), rng.random((50, d))
    nearest = [np.array([np.argmin(np.linalg.norm(X - q, p, axis=1)) for q in Q])
               for p in (1, 2, np.inf)]
    agree = (nearest[0] == nearest[1]) & (nearest[1] == nearest[2])
    print(f"d = {d:3d}: all three agree for {agree.sum()} of 50 queries")

# %% [markdown]
# ## L4: distance concentration

# %%
rng = np.random.default_rng(0)
dims = [2, 5, 10, 20, 50, 100, 200, 500, 1000]
ratios = []
for d in dims:
    X = rng.random((1000, d))
    dist = np.linalg.norm(X - rng.random(d), axis=1)
    ratios.append((dist.max() - dist.min()) / dist.min())
fig, ax = plt.subplots(figsize=(5, 4))
ax.loglog(dims, ratios, "o-")
ax.set_xlabel("dimension d"); ax.set_ylabel("(farthest - nearest) / nearest"); ax.grid(alpha=0.3)
fig.savefig("figures/ch06_concentration.png", dpi=150, bbox_inches="tight")
print([round(float(r), 2) for r in ratios])

# %% [markdown]
# ## L5: a tiny search engine

# %%
docs = ["the cat sat on the mat",
        "a cat and a dog play",
        "the dog chased the cat and the cat ran and the dog ran and the cat hid",
        "stock prices fell sharply today",
        "the market and stock prices rose"]
query = "cat dog"
vocab = sorted(set(" ".join(docs + [query]).split()))

def vectorize(text):
    words = text.split()
    return np.array([words.count(w) for w in vocab], dtype=float)

D = np.array([vectorize(s) for s in docs]); q = vectorize(query)
cos = D @ q / (np.linalg.norm(D, axis=1) * np.linalg.norm(q))
dist = np.linalg.norm(D - q, axis=1)
for title, order, score in (("cosine", np.argsort(-cos), cos), ("euclidean", np.argsort(dist), dist)):
    print(title)
    for i in order:
        print(f"  {score[i]:.3f}  {docs[i]}")
# Cosine similarity ignores length; Euclidean distance penalizes the long third sentence.

# %% [markdown]
# ## L6 (challenge): the lasso by proximal gradient steps

# %%
def soft(a, t):
    return np.sign(a) * np.maximum(np.abs(a) - t, 0.0)

def lasso(X, y, lam, steps=5000):
    step = 1.0 / np.linalg.norm(X, 2) ** 2
    w = np.zeros(X.shape[1])
    for _ in range(steps):
        w = soft(w - step * X.T @ (X @ w - y), step * lam)
    return w

rng = np.random.default_rng(2)
X = rng.standard_normal((100, 10))
w_true = np.array([3.0, -2.0, 1.5] + [0.0] * 7)
y = X @ w_true + 0.5 * rng.standard_normal(100)
for lam in (0.0, 1.0, 10.0, 50.0, 500.0):
    w = lasso(X, y, lam)
    print(f"lambda = {lam:5.1f}   zero weights: {int(np.sum(w == 0))}   first three: {np.round(w[:3], 2)}")
