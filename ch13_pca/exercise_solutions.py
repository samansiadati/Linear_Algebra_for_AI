# %% [markdown]
# # Chapter 13: Solutions to the Lab Exercises (L1 to L6)
# Try each exercise yourself before reading the solution.

# %%
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")          # remove this line in a notebook to show plots inline
import matplotlib.pyplot as plt

os.makedirs("figures", exist_ok=True)

def pca(X, k):
    mean = X.mean(axis=0)
    U, s, Vt = np.linalg.svd(X - mean, full_matrices=False)
    return mean, Vt[:k], s ** 2 / (len(X) - 1)

# %% [markdown]
# ## L1: principal directions and projections

# %%
rng = np.random.default_rng(0)
X = rng.standard_normal((150, 2)) @ np.linalg.cholesky([[4.0, 2.5], [2.5, 2.5]]).T
mean, V, var = pca(X, 2)
proj = mean + np.outer((X - mean) @ V[0], V[0])
fig, ax = plt.subplots(figsize=(5.5, 5))
ax.plot(*np.stack([X, proj], axis=1).transpose(2, 1, 0), color="tab:red", lw=0.5)
ax.plot(*X.T, ".", color="black")
for v, l in zip(V, var):
    ax.annotate("", xy=mean + 2 * np.sqrt(l) * v, xytext=mean,
                arrowprops=dict(arrowstyle="->", color="tab:blue", lw=2.5))
ax.set_aspect("equal")
fig.savefig("figures/ch13_directions.png", dpi=150, bbox_inches="tight")

# %% [markdown]
# ## L2: scree plot and cumulative explained variance

# %%
D = rng.standard_normal((300, 3)) @ rng.standard_normal((3, 20)) + 0.5 * rng.standard_normal((300, 20))
_, _, var = pca(D, 1)
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4))
a.plot(range(1, 21), var, "o-"); a.set_title("scree plot"); a.set_xlabel("component")
b.plot(range(1, 21), np.cumsum(var) / var.sum(), "o-"); b.set_title("cumulative ratio")
b.set_xlabel("number of components"); b.set_ylim(0, 1.05)
fig.savefig("figures/ch13_scree.png", dpi=150, bbox_inches="tight")

# %% [markdown]
# ## L3: mean image and components of synthetic images

# %%
y, x = np.mgrid[0:16, 0:16]
def blob(cx, cy):
    return np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / 12.0)
parts = [blob(4, 4), blob(11, 5), blob(8, 12)]
images = np.array([sum(rng.uniform(0, 1) * p for p in parts).ravel() for _ in range(400)])
images += 0.02 * rng.standard_normal(images.shape)
mean, V, var = pca(images, 3)
fig, axes = plt.subplots(1, 4, figsize=(11, 3))
for ax, im, title in zip(axes, [mean, *V], ["mean", "PC1", "PC2", "PC3"]):
    ax.imshow(im.reshape(16, 16), cmap="gray"); ax.set_title(title); ax.axis("off")
fig.savefig("figures/ch13_components.png", dpi=150, bbox_inches="tight")
print("explained by three components:", round(float(var[:3].sum() / var.sum()), 3))

# %% [markdown]
# ## L4: the effect of one outlier

# %%
X = rng.standard_normal((100, 2)) * np.array([3.0, 0.5])
for size in (0, 10, 30, 100):
    Y = np.vstack([X, [0.0, float(size)]]) if size else X
    _, V, _ = pca(Y, 1)
    angle = np.degrees(np.arctan2(abs(V[0, 1]), abs(V[0, 0])))
    print(f"outlier at height {size:3d}: first direction at {angle:5.1f} degrees")

# %% [markdown]
# ## L5: principal component regression against ridge

# %%
rng = np.random.default_rng(1)
def make(n):
    z = rng.standard_normal((n, 3))
    X = z @ W + 0.1 * rng.standard_normal((n, 15))
    return X, z @ np.array([2.0, -1.0, 0.5]) + 0.3 * rng.standard_normal(n)
W = rng.standard_normal((3, 15))
X, y_train = make(60); X_test, y_test = make(2000)
mean, ym = X.mean(axis=0), y_train.mean()
Xc = X - mean
for k in (1, 2, 3, 6, 15):
    _, V, _ = pca(X, k)
    T = Xc @ V.T
    coef = V.T @ np.linalg.lstsq(T, y_train - ym, rcond=None)[0]
    print(f"PCR  k = {k:2d}: test MSE {np.mean(((X_test - mean) @ coef + ym - y_test) ** 2):.3f}")
for lam in (0.01, 1.0, 10.0):
    coef = np.linalg.solve(Xc.T @ Xc + lam * np.eye(15), Xc.T @ (y_train - ym))
    print(f"ridge {lam:5.2f}: test MSE {np.mean(((X_test - mean) @ coef + ym - y_test) ** 2):.3f}")

# %% [markdown]
# ## L6 (challenge): a linear autoencoder

# %%
rng = np.random.default_rng(2)
D = rng.standard_normal((500, 6)) @ np.diag([3, 2, 0.5, 0.4, 0.3, 0.2])
Q, _ = np.linalg.qr(rng.standard_normal((6, 6)))
D = D @ Q.T
D -= D.mean(axis=0)
enc, dec = 0.1 * rng.standard_normal((2, 6)), 0.1 * rng.standard_normal((6, 2))
S = D.T @ D / len(D)
for step in range(5000):
    residual = dec @ enc - np.eye(6)
    g_dec, g_enc = residual @ S @ enc.T, dec.T @ residual @ S
    dec -= 0.05 * g_dec; enc -= 0.05 * g_enc
_, V, _ = pca(D, 2)
basis, _ = np.linalg.qr(dec)
cos = np.clip(np.linalg.svd(basis.T @ V.T, compute_uv=False), -1, 1)
print("principal angles in degrees:", np.round(np.degrees(np.arccos(cos)), 2))
