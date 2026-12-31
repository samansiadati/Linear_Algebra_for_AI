# %% [markdown]
# # Linear Algebra for AI: Chapter 16, Tensors and Decompositions
# ## Code Lab
#
# Companion code for Chapter 16. Requires Python 3.10+ and NumPy.
# Type the examples yourself, change them, and try to predict each output before you run the code.

# %% [markdown]
# ## Lab 1: Shapes, strides, and unfoldings

# %%
import numpy as np

X = np.arange(1, 9).reshape(2, 2, 2).transpose(1, 2, 0)   # slices X[:, :, k]
print(X[:, :, 0]); print(X[:, :, 1])
print(int(X[0, 1, 0]), int(X[1, 0, 1]), int((X ** 2).sum()))      # 2 7 204

def unfold(T, n):
    return np.moveaxis(T, n, 0).reshape(T.shape[n], -1)

for n in range(3):
    print(unfold(X, n).tolist())

A = np.zeros((3, 4))
print(A.strides, A.T.strides, np.shares_memory(A, A.T))           # (32, 8) (8, 32) True

M = np.array([[1, 2, 3], [4, 5, 6]])
print(M.reshape(3, 2).tolist())                  # [[1, 2], [3, 4], [5, 6]]
print(M.T.tolist())                              # [[1, 4], [2, 5], [3, 6]]

# %% [markdown]
# ## Lab 2: Broadcasting

# %%
rng = np.random.default_rng(0)
data = rng.standard_normal((100, 3)) * [1, 10, 100] + [5, 0, -5]
Z = (data - data.mean(axis=0)) / data.std(axis=0)
print(np.allclose(Z.mean(axis=0), 0), np.allclose(Z.std(axis=0), 1))    # True True

pred = rng.standard_normal((5, 1)); target = rng.standard_normal(5)
print((pred - target).shape)                     # (5, 5): the classic bug
print((pred[:, 0] - target).shape)               # (5,)

P = rng.standard_normal((200, 64)); Q = rng.standard_normal((300, 64))
D1 = ((P[:, None, :] - Q[None, :, :]) ** 2).sum(axis=-1)
D2 = (P ** 2).sum(1)[:, None] - 2 * P @ Q.T + (Q ** 2).sum(1)[None, :]
print(D1.shape, np.allclose(D1, D2))             # (200, 300) True
print(np.broadcast_to(np.arange(4.0), (3, 4)).strides)             # (0, 8)

try:
    np.ones((5, 3)) + np.ones(5)
except ValueError as err:
    print("error:", err)

# %% [markdown]
# ## Lab 3: Einsum and contraction order

# %%
A, B = rng.standard_normal((3, 4)), rng.standard_normal((4, 5))
x = rng.standard_normal(4); S = rng.standard_normal((4, 4))
checks = [np.allclose(np.einsum("ij,jk->ik", A, B), A @ B),
          np.allclose(np.einsum("ij,j->i", A, x), A @ x),
          np.allclose(np.einsum("ii->", S), np.trace(S)),
          np.allclose(np.einsum("i,ij,j->", x, S, x), x @ S @ x),
          np.allclose(np.einsum("ij->j", A), A.sum(axis=0))]
print(checks)                                    # all True

U = rng.standard_normal((10, 1000)); V = rng.standard_normal((1000, 10))
W = rng.standard_normal((10, 1000))
path, info = np.einsum_path("ij,jk,kl->il", U, V, W, optimize="optimal")
print(path)                                      # contract U with V first

# backward rule: exchange the index strings of the input and the output
C_bar = rng.standard_normal((3, 5))
A_bar = np.einsum("ik,jk->ij", C_bar, B)
num = np.zeros_like(A)
for idx in np.ndindex(A.shape):
    d = np.zeros_like(A); d[idx] = 1e-6
    num[idx] = np.sum(C_bar * ((A + d) @ B - (A - d) @ B)) / 2e-6
print(np.allclose(A_bar, num))                   # True

# %% [markdown]
# ## Lab 4: Mode products and Tucker

# %%
def mode_product(T, U, n):
    return np.moveaxis(np.tensordot(U, T, axes=(1, n)), 0, n)

def multi(T, matrices):
    for n, U in enumerate(matrices):
        T = mode_product(T, U, n)
    return T

def hosvd(T, ranks):
    factors = [np.linalg.svd(unfold(T, n), full_matrices=False)[0][:, :r]
               for n, r in enumerate(ranks)]
    return multi(T, [U.T for U in factors]), factors

core_true = rng.standard_normal((2, 3, 2))
bases = [rng.standard_normal((s, r)) for s, r in zip((20, 30, 25), (2, 3, 2))]
T = multi(core_true, bases)
print([int(np.linalg.matrix_rank(unfold(T, n))) for n in range(3)])      # [2, 3, 2]
core, factors = hosvd(T, (2, 3, 2))
print(np.allclose(multi(core, factors), T), core.shape)                  # True (2, 3, 2)

noisy = T + 0.5 * rng.standard_normal(T.shape)
core, factors = hosvd(noisy, (2, 3, 2))
approx = multi(core, factors)
tail = sum((np.linalg.svd(unfold(noisy, n), compute_uv=False)[r:] ** 2).sum()
           for n, r in enumerate((2, 3, 2)))
error = np.sum((noisy - approx) ** 2)
print(bool(error <= tail), np.isclose(error, np.sum(noisy ** 2) - np.sum(core ** 2)))

for sweep in range(5):                                                   # HOOI
    for n in range(3):
        Y = noisy
        for m in range(3):
            if m != n:
                Y = mode_product(Y, factors[m].T, m)
        factors[n] = np.linalg.svd(unfold(Y, n), full_matrices=False)[0][:, :core.shape[n]]
core = multi(noisy, [U.T for U in factors])
print(bool(np.sum((noisy - multi(core, factors)) ** 2) <= error + 1e-9))    # True
print(round(float(np.linalg.norm(multi(core, factors) - T) / np.linalg.norm(T)), 3),
      round(float(np.linalg.norm(noisy - T) / np.linalg.norm(T)), 3))    # denoised, noisy

# %% [markdown]
# ## Lab 5: CP by alternating least squares

# %%
def khatri_rao(B, C):
    return np.einsum("jr,kr->jkr", B, C).reshape(-1, B.shape[1])

def cp_als(T, R, steps=200, seed=0):
    g = np.random.default_rng(seed)
    F = [g.standard_normal((s, R)) for s in T.shape]
    for _ in range(steps):
        for n in range(3):
            B, C = [F[m] for m in range(3) if m != n]
            F[n] = unfold(T, n) @ khatri_rao(B, C) @ np.linalg.pinv((B.T @ B) * (C.T @ C))
    fit = np.einsum("ir,jr,kr->ijk", *F)
    return F, np.linalg.norm(T - fit) / np.linalg.norm(T)

true = [rng.standard_normal((s, 3)) for s in (10, 12, 8)]
T = np.einsum("ir,jr,kr->ijk", *true)
for R in (1, 2, 3):
    F, err = cp_als(T, R)
    print(R, f"{err:.1e}")

# the recovered factors match the true ones, up to order and scale
def unit(M):
    return M / np.linalg.norm(M, axis=0)
print(np.round(np.abs(unit(F[0]).T @ unit(true[0])).max(axis=1), 4))     # [1. 1. 1.]

# %% [markdown]
# ## Lab 6: Tensor train by repeated SVD

# %%
def tt_svd(T, tol=1e-10):
    cores, rank, rest = [], 1, T
    for size in T.shape[:-1]:
        U, s, Vt = np.linalg.svd(rest.reshape(rank * size, -1), full_matrices=False)
        keep = int((s > tol * s[0]).sum())
        cores.append(U[:, :keep].reshape(rank, size, keep))
        rest = s[:keep, None] * Vt[:keep]
        rank = keep
    cores.append(rest.reshape(rank, T.shape[-1], 1))
    return cores

def tt_full(cores):
    out = cores[0]
    for G in cores[1:]:
        out = np.tensordot(out, G, axes=(-1, 0))
    return out[0, ..., 0]

grid = np.linspace(0, 1, 6)
T = np.sin(sum(np.meshgrid(*[grid] * 6, indexing="ij")))      # sin(x1 + ... + x6)
cores = tt_svd(T)
print(T.size, sum(G.size for G in cores))                     # 46656 and far fewer
print([G.shape[2] for G in cores[:-1]])                       # all ranks equal 2
print(np.allclose(tt_full(cores), T))                         # True

# %% [markdown]
# ## Lab 7: Attention with einsum

# %%
b, h, n, d = 2, 4, 5, 8
Q, K, V = (rng.standard_normal((b, h, n, d)) for _ in range(3))
S = np.einsum("bhnk,bhmk->bhnm", Q, K) / np.sqrt(d)
P = np.exp(S - S.max(axis=-1, keepdims=True))
P /= P.sum(axis=-1, keepdims=True)
O = np.einsum("bhnm,bhmk->bhnk", P, V)
print(O.shape, np.allclose(P.sum(axis=-1), 1))                  # (2, 4, 5, 8) True
loop = np.array([[P[i, j] @ V[i, j] for j in range(h)] for i in range(b)])
print(np.allclose(O, loop))                                     # True

# %% [markdown]
# ## Lab 8: Strassen's algorithm as a CP decomposition

# %%
# columns: the seven products; rows: entries 11, 12, 21, 22
U = np.array([[1,0,1,0,1,-1,0], [0,0,0,0,1,0,1], [0,1,0,0,0,1,0], [1,1,0,1,0,0,-1]])
V = np.array([[1,1,0,-1,0,1,0], [0,0,1,0,0,1,0], [0,0,0,1,0,0,1], [1,0,-1,0,1,0,1]])
W = np.array([[1,0,0,1,-1,0,1], [0,0,1,0,1,0,0], [0,1,0,1,0,0,0], [1,-1,1,0,0,1,0]])

M = np.zeros((4, 4, 4), dtype=int)              # M[a, b, c]: coefficient of a*b in c
for i in range(2):
    for j in range(2):
        for k in range(2):
            M[2 * i + k, 2 * k + j, 2 * i + j] = 1
print(int(M.sum()), np.array_equal(M, np.einsum("ar,br,cr->abc", U, V, W)))   # 8 True

A, B = rng.standard_normal((2, 2)), rng.standard_normal((2, 2))
products = (U.T @ A.ravel()) * (V.T @ B.ravel())              # only 7 multiplications
print(np.allclose((W @ products).reshape(2, 2), A @ B))       # True

# %% [markdown]
# ## Lab 9: Power method, normalization, and blocks

# %%
a0, b0, c0 = (v / np.linalg.norm(v) for v in
              (rng.standard_normal(10), rng.standard_normal(12), rng.standard_normal(8)))
T1 = 5 * np.einsum("i,j,k->ijk", a0, b0, c0) + 0.05 * rng.standard_normal((10, 12, 8))
a, b, c = (np.ones(s) / np.sqrt(s) for s in T1.shape)
for it in range(20):
    a = np.einsum("ijk,j,k->i", T1, b, c); a /= np.linalg.norm(a)
    b = np.einsum("ijk,i,k->j", T1, a, c); b /= np.linalg.norm(b)
    c = np.einsum("ijk,i,j->k", T1, a, b); c /= np.linalg.norm(c)
lam = np.einsum("ijk,i,j,k->", T1, a, b, c)
print(round(float(lam), 1), round(float(abs(a @ a0)), 3))

small = np.arange(1, 9).reshape(2, 2, 2).transpose(1, 2, 0)
print(np.round(np.linalg.svd(unfold(small, 2), compute_uv=False) ** 2, 2))   # 202.42, 1.58

images = rng.standard_normal((4, 3, 5, 5))                # batch, channel, height, width
for name, axes in (("batch", (0, 2, 3)), ("layer", (1, 2, 3)), ("instance", (2, 3))):
    mean = images.mean(axis=axes, keepdims=True)
    out = (images - mean) / images.std(axis=axes, keepdims=True)
    print(name, mean.shape, np.allclose(out.mean(axis=axes), 0))

def pairwise_blocks(P, Q, size=50):
    parts = [((P[i:i + size, None] - Q[None]) ** 2).sum(-1) for i in range(0, len(P), size)]
    return np.vstack(parts)
P, Q = rng.standard_normal((200, 16)), rng.standard_normal((150, 16))
print(np.allclose(pairwise_blocks(P, Q), ((P[:, None] - Q[None]) ** 2).sum(-1)))    # True
