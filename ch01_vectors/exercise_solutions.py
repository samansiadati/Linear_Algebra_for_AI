# %% [markdown]
# # Chapter 1: Solutions to the Lab Exercises (L1 to L6)
# Try each exercise yourself before reading the solution.

# %%
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")          # remove this line in a notebook to show plots inline
import matplotlib.pyplot as plt

# %% [markdown]
# ## L1: add and scale for plain Python lists

# %%
def add(u, v):
    if len(u) != len(v):
        raise ValueError(f"dimension mismatch: {len(u)} vs {len(v)}")
    return [a + b for a, b in zip(u, v)]

def scale(c, v):
    return [c * a for a in v]

rng = np.random.default_rng(1)
for _ in range(5):
    p, q = rng.standard_normal((2, 4))
    assert np.allclose(add(list(p), list(q)), p + q)
    assert np.allclose(scale(2.5, list(p)), 2.5 * p)
print("L1 ok")

try:
    add([1, 2, 3], [1, 2])
except ValueError as err:
    print("ValueError:", err)

# %% [markdown]
# ## L2: normalize, with a documented policy for the zero vector

# %%
def normalize(v):
    """Return v / ||v||. Raises ValueError for the zero vector, which has no direction."""
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    if n == 0:
        raise ValueError("the zero vector cannot be normalized")
    return v / n

rng = np.random.default_rng(2)
print(all(np.isclose(np.linalg.norm(normalize(rng.standard_normal(6))), 1.0)
          for _ in range(10)))     # True

# %% [markdown]
# ## L3: top_k documents by cosine similarity

# %%
def top_k(query, docs, k):
    q = np.asarray(query, dtype=float)
    sims = []
    for i, doc in enumerate(docs):
        d = np.asarray(doc, dtype=float)
        sims.append(q @ d / (np.linalg.norm(q) * np.linalg.norm(d)))
    order = np.argsort(sims)[::-1]          # largest similarity first
    return [int(i) for i in order[:k]]

docs = [[3, 1, 0], [6, 2, 0], [0, 1, 4]]
print(top_k([0, 1, 3], docs, 1))            # [2]
print(top_k([3, 1, 0], docs, 2))            # documents 0 and 1 (tied at 1.0)

# %% [markdown]
# ## L4: the parallelogram law
#
# $\|u+v\|^2 + \|u-v\|^2 = 2\|u\|^2 + 2\|v\|^2$. Expanding both squares with the dot product, the cross terms
# $+2\,u\cdot v$ and $-2\,u\cdot v$ cancel.

# %%
rng = np.random.default_rng(3)
ok = all(np.isclose(np.linalg.norm(p + q) ** 2 + np.linalg.norm(p - q) ** 2,
                    2 * np.linalg.norm(p) ** 2 + 2 * np.linalg.norm(q) ** 2)
         for p, q in rng.standard_normal((1000, 2, 5)))
print(ok)                                   # True

# %% [markdown]
# ## L5: draw u, v and u + v

# %%
u, v = np.array([3.0, 1.0]), np.array([1.0, 2.0])
s = u + v
fig, ax = plt.subplots(figsize=(5, 4))

def arrow(start, vec, color, label=None, ls="-"):
    ax.annotate("", xy=start + vec, xytext=start,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=2, ls=ls))
    if label:
        ax.text(*(start + vec / 2), label, color=color, fontsize=12)

arrow(np.zeros(2), u, "tab:blue", "u")
arrow(np.zeros(2), v, "tab:red", "v")
arrow(np.zeros(2), s, "tab:green", "u+v")
arrow(v, u, "tab:blue", ls="--")           # dashed sides of the parallelogram
arrow(u, v, "tab:red", ls="--")
ax.set_xlim(-0.5, 5); ax.set_ylim(-0.5, 4); ax.set_aspect("equal"); ax.grid(alpha=0.3)
os.makedirs("figures", exist_ok=True)
fig.savefig("figures/ch01_addition.png", dpi=150, bbox_inches="tight")
print("saved figures/ch01_addition.png")

# %% [markdown]
# ## L6 (challenge): slope of average |cos| versus n on a log-log scale

# %%
rng = np.random.default_rng(4)
ns, means = [], []
for k in range(1, 15):
    n = 2 ** k
    A = rng.standard_normal((300, n)); B = rng.standard_normal((300, n))
    cos = np.sum(A * B, axis=1) / (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1))
    ns.append(n); means.append(np.mean(np.abs(cos)))

slope, intercept = np.polyfit(np.log(ns), np.log(means), 1)
print(f"estimated slope = {slope:.3f}  (theory: about -0.5)")

fig, ax = plt.subplots(figsize=(5, 4))
ax.loglog(ns, means, "o-", label="experiment")
ax.loglog(ns, np.sqrt(2 / (np.pi * np.array(ns))), "--", label=r"$\sqrt{2/(\pi n)}$")
ax.set_xlabel("dimension n"); ax.set_ylabel("average |cos|"); ax.legend(); ax.grid(alpha=0.3)
fig.savefig("figures/ch01_near_orthogonality.png", dpi=150, bbox_inches="tight")
