# %% [markdown]
# # Chapter 17: Solutions to the Lab Exercises (L1 to L6)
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

def softmax(S):
    e = np.exp(S - S.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

# %% [markdown]
# ## L1: word vectors in two dimensions
# The corpus is the one from Lab 1.

# %%
sentences = ["the cat drinks milk", "the dog drinks water", "the cat chases the dog",
             "a dog eats food", "a cat eats food", "the car needs fuel",
             "the truck needs fuel", "a car drives on the road", "a truck drives on the road"]
words = sorted({w for s in sentences for w in s.split()})
C = np.zeros((len(words), len(words)))
for s in sentences:
    t = s.split()
    for i, w in enumerate(t):
        for c in t[max(0, i - 2):i] + t[i + 1:i + 3]:
            C[words.index(w), words.index(c)] += 1
expected = np.outer(C.sum(1), C.sum(0)) / C.sum()
U, s, _ = np.linalg.svd(np.maximum(np.log(np.maximum(C, 1e-12) / expected), 0))
xy = U[:, :2] * np.sqrt(s[:2])
fig, ax = plt.subplots(figsize=(6, 5))
ax.scatter(*xy.T, s=12)
for w, p in zip(words, xy):
    ax.annotate(w, p, fontsize=8)
fig.savefig("figures/ch17_word_vectors.png", dpi=150, bbox_inches="tight")

# %% [markdown]
# ## L2: attention weights with and without a causal mask

# %%
X = rng.standard_normal((12, 8))
S = X @ X.T / np.sqrt(8)
masked = np.where(np.tril(np.ones((12, 12), dtype=bool)), S, -np.inf)
fig, axes = plt.subplots(1, 2, figsize=(8, 4))
for ax, (name, scores) in zip(axes, (("no mask", S), ("causal", masked))):
    ax.imshow(softmax(scores), cmap="viridis"); ax.set_title(name)
fig.savefig("figures/ch17_attention_masks.png", dpi=150, bbox_inches="tight")

# %% [markdown]
# ## L3: the time of attention against sequence length

# %%
for n in (500, 1000, 2000, 4000):
    Q = rng.standard_normal((n, 64))
    start = time.perf_counter()
    softmax(Q @ Q.T / 8) @ Q
    print(f"n = {n:4d}: {time.perf_counter() - start:.4f} s")
# For large n the time grows about fourfold when n doubles.

# %% [markdown]
# ## L4: compressing a matrix by truncated SVD

# %%
Q1, _ = np.linalg.qr(rng.standard_normal((300, 200)))
Q2, _ = np.linalg.qr(rng.standard_normal((200, 200)))
W = (Q1 * (1.0 / np.arange(1, 201) ** 1.5)) @ Q2.T
U, s, Vt = np.linalg.svd(W, full_matrices=False)
ranks = np.arange(1, 121)
error = [np.sqrt((s[r:] ** 2).sum() / (s ** 2).sum()) for r in ranks]
fig, ax = plt.subplots(figsize=(5.5, 4))
ax.semilogy(ranks * (300 + 200), error)
ax.axvline(300 * 200, ls="--", color="gray")
ax.set_xlabel("parameters"); ax.set_ylabel("relative error"); ax.grid(alpha=0.3)
fig.savefig("figures/ch17_compression.png", dpi=150, bbox_inches="tight")

# %% [markdown]
# ## L5: the recommender by alternating least squares
# Biases and factors are solved together by giving each side a constant feature.

# %%
users, items = 200, 100
g = np.random.default_rng(2)
true = (3.5 + g.normal(0, 0.4, (users, 1)) + g.normal(0, 0.4, (1, items))
        + g.standard_normal((users, 2)) @ g.standard_normal((2, items)) * 0.6)
ratings = true + 0.2 * g.standard_normal(true.shape)
split = g.random(true.shape)
train, test = split < 0.2, split > 0.9
mu, lam, k = ratings[train].mean(), 0.5, 2
bu, bi = np.zeros(users), np.zeros(items)
P, Q = 0.1 * g.standard_normal((users, k)), 0.1 * g.standard_normal((items, k))

def solve_side(R, mask, other, other_bias):
    F = np.column_stack([np.ones(len(other)), other])
    out = np.array([np.linalg.solve(F[m].T @ F[m] + lam * np.eye(F.shape[1]),
                                    F[m].T @ (r[m] - mu - other_bias[m]))
                    for r, m in zip(R, mask)])
    return out[:, 0], out[:, 1:]

for it in range(30):
    bu, P = solve_side(ratings, train, Q, bi)
    bi, Q = solve_side(ratings.T, train.T, P, bu)
pred = mu + bu[:, None] + bi[None, :] + P @ Q.T
print(f"ALS test RMSE: {np.sqrt(np.mean((pred - ratings)[test] ** 2)):.3f}")

# %% [markdown]
# ## L6 (challenge): when can superposed features be recovered?

# %%
def recovery(dim, k, features=400, trials=200):
    g = np.random.default_rng(1)
    D = g.standard_normal((features, dim))
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    found = 0
    for _ in range(trials):
        active = g.choice(features, k, replace=False)
        top = np.argsort(D @ D[active].sum(axis=0))[-k:]
        found += len(set(top) & set(active))
    return found / (trials * k)

counts = [1, 2, 4, 8, 16, 32]
fig, ax = plt.subplots(figsize=(5.5, 4))
for dim in (25, 50, 100, 200):
    ax.semilogx(counts, [recovery(dim, k) for k in counts], "o-", label=f"dimension {dim}")
ax.set_xlabel("active features"); ax.set_ylabel("fraction recovered"); ax.legend(); ax.grid(alpha=0.3)
fig.savefig("figures/ch17_superposition.png", dpi=150, bbox_inches="tight")
print("dimension 100:", [round(recovery(100, k), 2) for k in counts])
