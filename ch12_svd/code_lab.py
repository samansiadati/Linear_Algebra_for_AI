# %% [markdown]
# # Linear Algebra for AI: Chapter 12, Singular Value Decomposition
# ## Code Lab
#
# Companion code for Chapter 12. Requires Python 3.10+ and NumPy.
# Type the examples yourself, change them, and try to predict each output before you run the code.

# %% [markdown]
# ## Lab 1: The decomposition

# %%
import numpy as np

A = np.array([[3.0, 0.0], [4.0, 5.0]])
U, s, Vt = np.linalg.svd(A)
print(np.round(s, 4), np.round(s ** 2, 4))          # [6.7082 2.2361] [45.  5.]
print(np.allclose(U @ np.diag(s) @ Vt, A))          # True
print(round(float(s.prod()), 6))                    # 15.0

B = np.array([[1.0, 1, 0], [0, 1, 1]])
U, s, Vt = np.linalg.svd(B)
print(U.shape, s.shape, Vt.shape)                   # (2, 2) (2,) (3, 3)
print(np.round(s, 4))                               # [1.7321 1.    ]
print(np.allclose(B @ Vt[2], 0))                    # True: the null space

U, s, Vt = np.linalg.svd(B, full_matrices=False)
print(U.shape, s.shape, Vt.shape)                   # (2, 2) (2,) (2, 3)
print(np.round(3 * np.linalg.pinv(B), 6))

N = np.array([[0.0, 100.0], [0.0, 0.0]])
print(np.linalg.svd(N, compute_uv=False), np.abs(np.linalg.eigvals(N)))

# %% [markdown]
# ## Lab 2: Rank, norms, and stability

# %%
rng = np.random.default_rng(0)
low = rng.standard_normal((50, 3)) @ rng.standard_normal((3, 40))
noisy = low + 1e-8 * rng.standard_normal((50, 40))
s = np.linalg.svd(noisy, compute_uv=False)
print(int((s > 1e-12).sum()), int((s > 1e-6).sum()))        # 40 3

M = rng.standard_normal((6, 4))
s = np.linalg.svd(M, compute_uv=False)
print(np.isclose(s[0], np.linalg.norm(M, 2)),
      np.isclose(np.sqrt((s ** 2).sum()), np.linalg.norm(M, "fro")),
      np.isclose(s.sum(), np.linalg.norm(M, "nuc")))        # True True True

E = 0.01 * rng.standard_normal((6, 4))
change = np.abs(np.linalg.svd(M + E, compute_uv=False) - s)
print(bool(change.max() <= np.linalg.norm(E, 2)))           # True

U, s, Vt = np.linalg.svd(rng.standard_normal((5, 5)))
S = (U * s) @ Vt
singular = S - s[-1] * np.outer(U[:, -1], Vt[-1])
print(np.linalg.matrix_rank(S), np.linalg.matrix_rank(singular))     # 5 4
print(np.isclose(np.linalg.norm(S - singular, 2), s[-1]))            # True

# %% [markdown]
# ## Lab 3: Best low-rank approximation

# %%
def truncate(A, k):
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    return (U[:, :k] * s[:k]) @ Vt[:k]

print(np.round(truncate(A, 1), 6))

M = rng.standard_normal((30, 20))
s = np.linalg.svd(M, compute_uv=False)
k = 5
err = M - truncate(M, k)
print(np.isclose(np.linalg.norm(err, 2), s[k]))                      # True
print(np.isclose(np.linalg.norm(err, "fro") ** 2, (s[k:] ** 2).sum()))     # True

# no random rank-5 matrix does better
best = np.linalg.norm(err, "fro")
trials = [np.linalg.norm(M - rng.standard_normal((30, k)) @ rng.standard_normal((k, 20)))
          for _ in range(200)]
print(bool(min(trials) > best))                                      # True

# %% [markdown]
# ## Lab 4: Image compression and denoising

# %%
def test_image(n=256):
    y, x = np.mgrid[0:n, 0:n] / n
    img = 0.3 * x + 0.2 * y
    img[(x - 0.35) ** 2 + (y - 0.35) ** 2 < 0.04] = 0.9          # disc
    img[(x > 0.55) & (x < 0.85) & (y > 0.5) & (y < 0.8)] = 0.1   # square
    img[(np.abs(x - y - 0.2) < 0.01)] = 1.0                      # thin line
    return img

def psnr(a, b):
    return float(10 * np.log10(1.0 / np.mean((a - b) ** 2)))

img = test_image()
m, n = img.shape
for k in (5, 20, 50):
    approx = truncate(img, k)
    print(k, f"stored {k * (m + n + 1) / (m * n):.1%}",
          f"PSNR {psnr(img, approx):.1f} dB")

clean = truncate(img, 20)
noisy = clean + 0.1 * rng.standard_normal(clean.shape)
for k in (2, 10, 30, 256):
    print(k, round(psnr(clean, truncate(noisy, k)), 1))

print(np.linalg.matrix_rank(np.eye(64)[::-1]))                       # 64

# %% [markdown]
# ## Lab 5: Total least squares and Procrustes

# %%
t = rng.standard_normal(500)
pts = np.column_stack([t, 2 * t]) + 0.4 * rng.standard_normal((500, 2))
Z = pts - pts.mean(axis=0)
normal = np.linalg.svd(Z)[2][-1]
slope_tls = -normal[0] / normal[1]
slope_ols = (Z[:, 0] @ Z[:, 1]) / (Z[:, 0] @ Z[:, 0])
print(round(float(slope_ols), 2), round(float(slope_tls), 2))       # true slope: 2

def procrustes(X, Y):
    U, _, Vt = np.linalg.svd(Y @ X.T)
    return U @ Vt

R_true, _ = np.linalg.qr(rng.standard_normal((5, 5)))
X = rng.standard_normal((5, 100))
Y = R_true @ X + 0.01 * rng.standard_normal((5, 100))
R = procrustes(X, Y)
print(np.allclose(R.T @ R, np.eye(5)), round(float(np.abs(R - R_true).max()), 2))

# %% [markdown]
# ## Lab 6: Latent semantic analysis

# %%
terms = ["car", "auto", "engine", "cat", "pet"]
T = np.array([[1, 0, 0, 1], [0, 1, 0, 0], [1, 1, 0, 0],
              [0, 0, 1, 0], [0, 0, 1, 0]], dtype=float)
query = np.array([0, 1, 0, 0, 0], dtype=float)                   # "auto"

def cosines(q, D):
    return D.T @ q / (np.linalg.norm(q) * np.linalg.norm(D, axis=0))

print(np.round(cosines(query, T), 2))                 # d4 scores 0
U, s, Vt = np.linalg.svd(T, full_matrices=False)
Uk = U[:, :2]
print(np.round(s, 3))
print(np.round(cosines(Uk.T @ query, Uk.T @ T), 2))   # d4 now matches

# %% [markdown]
# ## Lab 7: Randomized SVD

# %%
def randomized_svd(A, k, p=10, power=2, seed=0):
    g = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(A @ g.standard_normal((A.shape[1], k + p)))
    for _ in range(power):
        Z, _ = np.linalg.qr(A.T @ Q)
        Q, _ = np.linalg.qr(A @ Z)
    U_small, s, Vt = np.linalg.svd(Q.T @ A, full_matrices=False)
    return (Q @ U_small)[:, :k], s[:k], Vt[:k]

left, _ = np.linalg.qr(rng.standard_normal((1000, 200)))
right, _ = np.linalg.qr(rng.standard_normal((800, 200)))
spectrum = 0.9 ** np.arange(200)
big = (left * spectrum) @ right.T
U, s, Vt = randomized_svd(big, 10)
print(np.allclose(s, spectrum[:10], rtol=1e-4))                  # True

# %% [markdown]
# ## Lab 8: Deblurring with truncated SVD

# %%
n = 100
i = np.arange(n)
Blur = np.exp(-(i[:, None] - i[None, :]) ** 2 / (2 * 3.0 ** 2))
Blur /= Blur.sum(axis=1, keepdims=True)
x_true = np.where((i > 30) & (i < 60), 1.0, 0.0)
g = np.random.default_rng(4)
b = Blur @ x_true + 1e-3 * g.standard_normal(n)

U, s, Vt = np.linalg.svd(Blur)
def tsvd(k):
    return Vt[:k].T @ ((U[:, :k].T @ b) / s[:k])

naive = np.linalg.solve(Blur, b)
print(f"naive error   {np.linalg.norm(naive - x_true):.1e}")
for k in (5, 10, 20, 30, 60):
    print(f"k = {k:2d}  error {np.linalg.norm(tsvd(k) - x_true):.2f}")

# %% [markdown]
# ## Lab 9: Principal angles and matrix completion

# %%
Q1 = np.eye(3)[:, :2]
Q2, _ = np.linalg.qr(np.array([[1.0, 0], [0, 1], [0, 1]]))
cos = np.linalg.svd(Q1.T @ Q2, compute_uv=False)
print(np.round(np.degrees(np.arccos(np.clip(cos, -1, 1))), 1))   # [ 0. 45.]

g = np.random.default_rng(5)
truth = g.standard_normal((60, 2)) @ g.standard_normal((2, 50))
seen = g.random(truth.shape) < 0.5
Z = np.zeros_like(truth)
for step in range(1000):
    U, s, Vt = np.linalg.svd(np.where(seen, truth, Z), full_matrices=False)
    Z = (U * np.maximum(s - 0.1, 0)) @ Vt
error = np.linalg.norm((Z - truth)[~seen]) / np.linalg.norm(truth[~seen])
print(bool(error < 0.05), np.linalg.matrix_rank(Z, tol=1e-6))
