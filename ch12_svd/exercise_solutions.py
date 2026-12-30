# %% [markdown]
# # Chapter 12: Solutions to the Lab Exercises (L1 to L6)
# Try each exercise yourself before reading the solution.

# %%
import os
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")          # remove this line in a notebook to show plots inline
import matplotlib.pyplot as plt

os.makedirs("figures", exist_ok=True)

def truncate(A, k):
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    return (U[:, :k] * s[:k]) @ Vt[:k]

def test_image(n=256):
    y, x = np.mgrid[0:n, 0:n] / n
    img = 0.3 * x + 0.2 * y
    img[(x - 0.35) ** 2 + (y - 0.35) ** 2 < 0.04] = 0.9
    img[(x > 0.55) & (x < 0.85) & (y > 0.5) & (y < 0.8)] = 0.1
    img[(np.abs(x - y - 0.2) < 0.01)] = 1.0
    return img

def psnr(a, b):
    return 10 * np.log10(1.0 / np.mean((a - b) ** 2))

def show(ax, im, title):
    ax.imshow(np.clip(im, 0, 1), cmap="gray", vmin=0, vmax=1); ax.set_title(title); ax.axis("off")

img = test_image()

# %% [markdown]
# ## L1: circle, ellipse, and singular vectors

# %%
A = np.array([[3.0, 0.0], [4.0, 5.0]])
U, s, Vt = np.linalg.svd(A)
t = np.linspace(0, 2 * np.pi, 400)
circle = np.vstack([np.cos(t), np.sin(t)])
fig, (left, right) = plt.subplots(1, 2, figsize=(9, 4.5))
left.plot(*circle); right.plot(*(A @ circle))
for k, colour in enumerate(("tab:red", "tab:green")):
    left.plot([0, Vt[k, 0]], [0, Vt[k, 1]], color=colour, lw=2)
    right.plot([0, s[k] * U[0, k]], [0, s[k] * U[1, k]], color=colour, lw=2)
left.set_aspect("equal"); right.set_aspect("equal")
fig.savefig("figures/ch12_geometry.png", dpi=150, bbox_inches="tight")

# %% [markdown]
# ## L2: the image and its approximations

# %%
fig, axes = plt.subplots(1, 4, figsize=(14, 3.8))
show(axes[0], img, "original")
for ax, k in zip(axes[1:], (5, 20, 50)):
    show(ax, truncate(img, k), f"rank {k}")
fig.savefig("figures/ch12_compression.png", dpi=150, bbox_inches="tight")

# %% [markdown]
# ## L3: singular values of an image and of noise

# %%
rng = np.random.default_rng(0)
noise = rng.standard_normal(img.shape) * img.std()
fig, ax = plt.subplots(figsize=(5.5, 4))
for name, M in (("image", img), ("noise", noise)):
    ax.semilogy(np.linalg.svd(M, compute_uv=False) + 1e-16, label=name)
ax.set_ylim(1e-3, None); ax.set_xlabel("index"); ax.legend(); ax.grid(alpha=0.3)
fig.savefig("figures/ch12_spectra.png", dpi=150, bbox_inches="tight")

# %% [markdown]
# ## L4: block-wise against global compression, at equal storage

# %%
def blockwise(M, size, k):
    out = np.zeros_like(M)
    for i in range(0, M.shape[0], size):
        for j in range(0, M.shape[1], size):
            out[i:i + size, j:j + size] = truncate(M[i:i + size, j:j + size], k)
    return out

blocks = (256 // 32) ** 2
for k in (1, 3, 6):
    numbers = blocks * k * (32 + 32 + 1)
    k_global = numbers // (256 + 256 + 1)
    print(f"storage {numbers:6d}: blocks {psnr(img, blockwise(img, 32, k)):.1f} dB, "
          f"whole image (rank {k_global}) {psnr(img, truncate(img, k_global)):.1f} dB")

# %% [markdown]
# ## L5: matrix completion by alternating least squares

# %%
rng = np.random.default_rng(1)
truth = rng.standard_normal((60, 3)) @ rng.standard_normal((3, 50))
seen = rng.random(truth.shape) < 0.5
k, lam = 3, 1e-3
P, Q = rng.standard_normal((60, k)), rng.standard_normal((50, k))

def solve_side(R, mask, F):
    return np.array([np.linalg.solve(F[m].T @ F[m] + lam * np.eye(k), F[m].T @ r[m])
                     for r, m in zip(R, mask)])

for it in range(200):
    P = solve_side(truth, seen, Q)
    Q = solve_side(truth.T, seen.T, P)
err = np.linalg.norm((P @ Q.T - truth)[~seen]) / np.linalg.norm(truth[~seen])
print(f"relative error on unseen entries: {err:.1e}")

# %% [markdown]
# ## L6 (challenge): randomized against full SVD

# %%
def randomized(A, k, p=10):
    g = np.random.default_rng(0)
    Q, _ = np.linalg.qr(A @ g.standard_normal((A.shape[1], k + p)))
    U, s, Vt = np.linalg.svd(Q.T @ A, full_matrices=False)
    return (Q @ U)[:, :k], s[:k], Vt[:k]

for n in (250, 500, 1000, 2000):
    A = rng.standard_normal((n, 20)) @ rng.standard_normal((20, n))
    start = time.perf_counter(); np.linalg.svd(A, full_matrices=False); full = time.perf_counter() - start
    start = time.perf_counter(); randomized(A, 20); fast = time.perf_counter() - start
    print(f"n = {n:4d}   full {full:.3f} s   randomized {fast:.3f} s")
