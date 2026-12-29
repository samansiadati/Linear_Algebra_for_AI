# %% [markdown]
# # Chapter 8: Solutions to the Lab Exercises (L1 to L6)
# Try each exercise yourself before reading the solution.

# %%
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")          # remove this line in a notebook to show plots inline
import matplotlib.pyplot as plt

os.makedirs("figures", exist_ok=True)

def rotation(t):
    return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])

def shear(k):
    return np.array([[1.0, k], [0.0, 1.0]])

def panel(ax, title):
    ax.set_title(title); ax.set_aspect("equal"); ax.grid(alpha=0.3)

# %% [markdown]
# ## L1: the letter F under four maps

# %%
F = np.array([[0, 0, 2, 2, 0.6, 0.6, 1.6, 1.6, 0.6, 0.6, 0, 0],
              [0, 3, 3, 2.4, 2.4, 1.8, 1.8, 1.2, 1.2, 0, 0, 0]], dtype=float)
cases = [("scaling", np.diag([1.5, 0.6])), ("rotation", rotation(np.radians(40))),
         ("reflection", np.array([[-1.0, 0], [0, 1]])), ("shear", shear(0.7))]
fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
for ax, (name, M) in zip(axes, cases):
    ax.fill(*F, alpha=0.3); ax.fill(*(M @ F), alpha=0.6); panel(ax, name)
fig.savefig("figures/ch08_letter_F.png", dpi=150, bbox_inches="tight")

# %% [markdown]
# ## L2: a grid under a linear and a nonlinear map

# %%
s = np.linspace(-1, 1, 100)
lines = [np.vstack([np.full_like(s, c), s]) for c in np.linspace(-1, 1, 9)]
lines += [line[::-1] for line in lines]
A = np.array([[1.0, 0.6], [0.2, 0.9]])
maps = [("original", lambda p: p), ("linear", lambda p: A @ p),
        ("nonlinear", lambda p: np.tanh(2 * (A @ p)))]
fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
for ax, (name, f) in zip(axes, maps):
    for line in lines:
        ax.plot(*f(line), color="tab:blue", lw=0.8)
    panel(ax, name)
fig.savefig("figures/ch08_grid.png", dpi=150, bbox_inches="tight")

# %% [markdown]
# ## L3: a rotation as three shears

# %%
theta = np.radians(60)
steps = [("start", np.eye(2)), ("shear x", shear(-np.tan(theta / 2))),
         ("shear y", np.array([[1.0, 0], [np.sin(theta), 1]])), ("shear x", shear(-np.tan(theta / 2)))]
P = F.copy()
fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
for ax, (name, M) in zip(axes, steps):
    P = M @ P
    ax.fill(*P, alpha=0.6); ax.set_xlim(-5, 4); ax.set_ylim(-1, 5); panel(ax, name)
print(np.allclose(P, rotation(theta) @ F))
fig.savefig("figures/ch08_three_shears.png", dpi=150, bbox_inches="tight")

# %% [markdown]
# ## L4: scale and rotate about a point

# %%
def about_point(s, t, p):
    def translate(v):
        M = np.eye(3); M[:2, 2] = v
        return M
    core = np.eye(3); core[:2, :2] = s * rotation(t)
    return translate(p) @ core @ translate(-np.asarray(p))

p = np.array([2.0, -1.0])
M = about_point(3.0, 1.2, p)
print(np.allclose(M @ np.append(p, 1), np.append(p, 1)))

# %% [markdown]
# ## L5: rotate an image and rotate it back

# %%
def warp(img, A):
    h, w = img.shape
    centre = np.array([[(w - 1) / 2], [(h - 1) / 2]])
    ys, xs = np.mgrid[0:h, 0:w]
    out_xy = np.vstack([xs.ravel(), ys.ravel()]) - centre
    src = np.rint(np.linalg.solve(A, out_xy) + centre).astype(int)
    ok = (src[0] >= 0) & (src[0] < w) & (src[1] >= 0) & (src[1] < h)
    out = np.zeros(h * w)
    out[ok] = img[src[1, ok], src[0, ok]]
    return out.reshape(h, w)

img = np.zeros((32, 32)); img[6:26, 8:12] = 1; img[6:10, 8:24] = 1; img[14:18, 8:20] = 1
turned = warp(img, rotation(np.radians(30)))
back = warp(turned, rotation(np.radians(-30)))
print("pixels that differ:", int(np.sum(img != back)))
# Each rotation rounds positions to whole pixels (and may cut off corners), so information is lost.
fig, axes = plt.subplots(1, 3, figsize=(9, 3.2))
for ax, (name, im) in zip(axes, (("original", img), ("rotated", turned), ("rotated back", back))):
    ax.imshow(im, cmap="gray"); ax.set_title(name); ax.axis("off")
fig.savefig("figures/ch08_image_rotation.png", dpi=150, bbox_inches="tight")

# %% [markdown]
# ## L6 (challenge): training the XOR network

# %%
X = np.array([[0, 0, 1, 1], [0, 1, 0, 1]], dtype=float)
y = np.array([0.0, 1.0, 1.0, 0.0])

def train(seed, steps=5000, lr=0.05):
    rng = np.random.default_rng(seed)
    W, b = rng.standard_normal((2, 2)), rng.standard_normal((2, 1))
    v, c = rng.standard_normal(2), 0.0
    for _ in range(steps):
        z = W @ X + b
        h = np.maximum(z, 0)
        err = v @ h + c - y                      # gradient of half the squared error
        gh = np.outer(v, err) * (z > 0)
        v -= lr * h @ err / 4; c -= lr * err.mean()
        W -= lr * gh @ X.T / 4; b -= lr * gh.sum(axis=1, keepdims=True) / 4
    return float(np.mean((v @ np.maximum(W @ X + b, 0) + c - y) ** 2))

losses = [train(seed) for seed in range(20)]
print(f"solved from {sum(l < 1e-3 for l in losses)} of 20 starting points")
# With only two hidden units, some starts get stuck, for example when a ReLU is never active.
