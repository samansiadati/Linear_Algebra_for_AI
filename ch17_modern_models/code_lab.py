# %% [markdown]
# # Linear Algebra for AI: Chapter 17, Linear Algebra Inside Modern Models
# ## Code Lab
#
# Companion code for Chapter 17. Requires Python 3.10+ and NumPy.
# Type the examples yourself, change them, and try to predict each output before you run the code.

# %% [markdown]
# ## Lab 1: Word vectors from co-occurrence

# %%
import numpy as np

sentences = ["the cat drinks milk", "the dog drinks water", "the cat chases the dog",
             "a dog eats food", "a cat eats food", "the car needs fuel",
             "the truck needs fuel", "a car drives on the road", "a truck drives on the road"]
words = sorted({w for s in sentences for w in s.split()})
index = {w: i for i, w in enumerate(words)}
C = np.zeros((len(words), len(words)))
for s in sentences:
    t = s.split()
    for i, w in enumerate(t):
        for c in t[max(0, i - 2):i] + t[i + 1:i + 3]:
            C[index[w], index[c]] += 1

total = C.sum()
expected = np.outer(C.sum(axis=1), C.sum(axis=0)) / total
PPMI = np.maximum(np.log(np.maximum(C, 1e-12) / expected), 0)
U, s, Vt = np.linalg.svd(PPMI)
E = U[:, :4] * np.sqrt(s[:4])                       # one row per word

def cosine(a, b):
    a, b = E[index[a]], E[index[b]]
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))

for pair in (("cat", "dog"), ("car", "truck"), ("cat", "car"), ("dog", "truck")):
    print(pair, round(cosine(*pair), 2))

one_hot = np.eye(len(words))[index["cat"]]
print(np.allclose(one_hot @ E, E[index["cat"]]))    # True

# %% [markdown]
# ## Lab 2: Positions as rotations

# %%
def rope(x, t, base=10000.0):
    """Rotate consecutive pairs of coordinates of x by angles proportional to t."""
    d = len(x)
    angle = t / base ** (np.arange(0, d, 2) / d)
    c, s = np.cos(angle), np.sin(angle)
    out = np.empty(d)
    out[0::2] = c * x[0::2] - s * x[1::2]
    out[1::2] = s * x[0::2] + c * x[1::2]
    return out

rng = np.random.default_rng(0)
q, k = rng.standard_normal(8), rng.standard_normal(8)
print(round(float(rope(q, 3) @ rope(k, 7)), 6), round(float(rope(q, 103) @ rope(k, 107)), 6))
print(np.isclose(np.linalg.norm(rope(q, 50)), np.linalg.norm(q)))      # True

# %% [markdown]
# ## Lab 3: Attention from scratch

# %%
def softmax(S):
    e = np.exp(S - S.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

def attention(Q, K, V, causal=False):
    S = Q @ np.swapaxes(K, -1, -2) / np.sqrt(Q.shape[-1])
    if causal:
        S = np.where(np.tril(np.ones(S.shape[-2:], dtype=bool)), S, -np.inf)
    A = softmax(S)
    return A @ V, A

X = np.array([[1.0, 0], [0, 1], [1, 1]])
O, A = attention(X, X, X)
print(np.round(A[0], 2), np.round(O[0], 2))

X = rng.standard_normal((6, 16))
Wq, Wk, Wv = (rng.standard_normal((16, 16)) / 4 for _ in range(3))
O, A = attention(X @ Wq, X @ Wk, X @ Wv)
P = np.eye(6)[rng.permutation(6)]
O2, _ = attention(P @ X @ Wq, P @ X @ Wk, P @ X @ Wv)
print(np.allclose(O2, P @ O))                                   # True

O, A = attention(X @ Wq, X @ Wk, X @ Wv, causal=True)
X2 = X.copy(); X2[4:] += 1.0                                    # change the future
O2, _ = attention(X2 @ Wq, X2 @ Wk, X2 @ Wv, causal=True)
print(np.allclose(O[:4], O2[:4]), np.allclose(O[4:], O2[4:]))   # True False

for d in (16, 256, 4096):
    a, b = rng.standard_normal((2000, d)), rng.standard_normal((2000, d))
    print(d, round(float((a * b).sum(1).std()), 1), "about", round(d ** 0.5, 1))

# %% [markdown]
# ## Lab 4: A transformer block and a key--value cache

# %%
n, d, h = 10, 32, 4
W = {name: rng.standard_normal((d, d)) / np.sqrt(d) for name in "QKVO"}
W1 = rng.standard_normal((d, 4 * d)) * np.sqrt(2 / d)
W2 = rng.standard_normal((4 * d, d)) / np.sqrt(4 * d)

def norm(X):
    return (X - X.mean(-1, keepdims=True)) / (X.std(-1, keepdims=True) + 1e-5)

def multi_head(X):
    split = lambda M: M.reshape(len(X), h, d // h).transpose(1, 0, 2)
    O, _ = attention(split(X @ W["Q"]), split(X @ W["K"]), split(X @ W["V"]), causal=True)
    return O.transpose(1, 0, 2).reshape(len(X), d) @ W["O"]

def block(X):
    X = X + multi_head(norm(X))
    return X + np.maximum(norm(X) @ W1, 0) @ W2

X = rng.standard_normal((n, d))
print(block(X).shape, np.allclose(block(X)[:7], block(X[:7])))   # (10, 32) True
print(sum(M.size for M in W.values()), W1.size + W2.size)        # 4096 8192

# one head, token by token, with a cache of keys and values
Q, K, V = X @ W["Q"], X @ W["K"], X @ W["V"]
full, _ = attention(Q, K, V, causal=True)
K_cache, V_cache, outputs = np.empty((0, d)), np.empty((0, d)), []
for t in range(n):
    K_cache = np.vstack([K_cache, K[t]]); V_cache = np.vstack([V_cache, V[t]])
    weights = softmax(K_cache @ Q[t] / np.sqrt(d))
    outputs.append(weights @ V_cache)
print(np.allclose(np.array(outputs), full))                      # True

# %% [markdown]
# ## Lab 5: Low-rank adaptation

# %%
m, n_in = 40, 30
W0 = rng.standard_normal((m, n_in)) / np.sqrt(n_in)
change = rng.standard_normal((m, 3)) @ rng.standard_normal((3, n_in)) / 10
X = rng.standard_normal((500, n_in))
Y = X @ (W0 + change).T

def train_lora(r, steps=3000, lr=0.05):
    g = np.random.default_rng(1)
    A, B = g.standard_normal((r, n_in)) / np.sqrt(n_in), np.zeros((m, r))
    for _ in range(steps):
        G = ((X @ (W0 + B @ A).T - Y).T @ X) / len(X)          # gradient w.r.t. W'
        B, A = B - lr * G @ A.T, A - lr * B.T @ G
    return A, B

s = np.linalg.svd(change, compute_uv=False)
for r in (1, 2, 3, 6):
    A, B = train_lora(r)
    error = np.linalg.norm(B @ A - change) / np.linalg.norm(change)
    best = np.sqrt((s[r:] ** 2).sum()) / np.linalg.norm(change)
    print(f"r = {r}: {r * (m + n_in):3d} parameters of {m * n_in}, "
          f"error {error:.3f}, best possible {best:.3f}")

merged = W0 + B @ A
print(np.allclose(X @ merged.T, X @ W0.T + (X @ A.T) @ B.T))   # True

# %% [markdown]
# ## Lab 6: A recommender

# %%
users, items = 200, 100
g = np.random.default_rng(2)
true = (3.5 + g.normal(0, 0.4, (users, 1)) + g.normal(0, 0.4, (1, items))
        + g.standard_normal((users, 2)) @ g.standard_normal((2, items)) * 0.6)
ratings = true + 0.2 * g.standard_normal(true.shape)
split = g.random(true.shape)
train, test = split < 0.2, split > 0.9

def fit(k, lam=0.05, lr=0.02, epochs=60):
    g = np.random.default_rng(3)
    mu = ratings[train].mean()
    bu, bi = np.zeros(users), np.zeros(items)
    P, Q = 0.1 * g.standard_normal((users, k)), 0.1 * g.standard_normal((items, k))
    pairs = np.argwhere(train)
    for _ in range(epochs):
        for u, i in g.permutation(pairs):
            e = ratings[u, i] - (mu + bu[u] + bi[i] + P[u] @ Q[i])
            bu[u] += lr * (e - lam * bu[u]); bi[i] += lr * (e - lam * bi[i])
            P[u], Q[i] = (P[u] + lr * (e * Q[i] - lam * P[u]),
                          Q[i] + lr * (e * P[u] - lam * Q[i]))
    return mu + bu[:, None] + bi[None, :] + P @ Q.T

def rmse(pred):
    return float(np.sqrt(np.mean((pred - ratings)[test] ** 2)))

print(f"global mean     {rmse(np.full(true.shape, ratings[train].mean())):.3f}")
for k in (0, 2, 10):
    print(f"k = {k:2d}          {rmse(fit(k)):.3f}")

# %% [markdown]
# ## Lab 7: Retrieval

# %%
g = np.random.default_rng(4)
centres = g.standard_normal((50, 128))
docs = centres[g.integers(0, 50, 20000)] + 0.6 * g.standard_normal((20000, 128))
docs /= np.linalg.norm(docs, axis=1, keepdims=True)
queries = docs[:100] + 0.05 * g.standard_normal((100, 128))
exact = np.argsort(-(queries @ docs.T), axis=1)[:, :10]

for dim in (16, 64):
    R = g.standard_normal((128, dim)) / np.sqrt(dim)
    short = -((queries @ R) @ (docs @ R).T)
    candidates = np.argsort(short, axis=1)[:, :100]         # cheap first pass
    found = 0
    for q, cand, truth in zip(queries, candidates, exact):
        best = cand[np.argsort(-(docs[cand] @ q))[:10]]     # exact re-ranking
        found += len(set(best) & set(truth))
    print(dim, "recall@10 =", found / 1000)

# %% [markdown]
# ## Lab 8: Linear attention and superposition

# %%
import time
phi = lambda Z: np.where(Z > 0, Z + 1, np.exp(Z))           # a positive feature map
n, d = 4000, 32
Q, K, V = (rng.standard_normal((n, d)) for _ in range(3))

def slow():
    W = phi(Q) @ phi(K).T
    return (W / W.sum(1, keepdims=True)) @ V

def fast():
    norm_ = phi(Q) @ phi(K).sum(axis=0)
    return phi(Q) @ (phi(K).T @ V) / norm_[:, None]

start = time.perf_counter(); a = slow(); t1 = time.perf_counter() - start
start = time.perf_counter(); b = fast(); t2 = time.perf_counter() - start
print(np.allclose(a, b), t1 > t2)                             # True True

features, dim = 400, 100
D = rng.standard_normal((features, dim))
D /= np.linalg.norm(D, axis=1, keepdims=True)
active = rng.choice(features, 3, replace=False)
x = D[active].sum(axis=0)                                     # 3 features in 100 numbers
score = D @ x
print(sorted(active.tolist()))
print(sorted(np.argsort(score)[-3:].tolist()))                # the same three
print(round(float(score[active].min()), 2), round(float(np.delete(score, active).max()), 2))

# %% [markdown]
# ## Lab 9: Loss gradients, patches, and graph layers

# %%
g = np.random.default_rng(5)
H, U = g.standard_normal((6, 8)), g.standard_normal((20, 8))
target = g.integers(0, 20, 6)

def lm_loss(H, U):
    P = softmax(H @ U.T)
    return -np.mean(np.log(P[np.arange(len(H)), target]))

P = softmax(H @ U.T); Y = np.eye(20)[target]
grad_U = (P - Y).T @ H / len(H)
num = np.zeros_like(U)
for i in np.ndindex(U.shape):
    step = np.zeros_like(U); step[i] = 1e-5
    num[i] = (lm_loss(H, U + step) - lm_loss(H, U - step)) / 2e-5
print(np.allclose(num, grad_U))                                  # True
print(round(float(np.exp(lm_loss(np.zeros((6, 8)), U))), 6))     # perplexity 20.0

image = g.random((224, 224, 3))
patches = image.reshape(14, 16, 14, 16, 3).transpose(0, 2, 1, 3, 4).reshape(196, 768)
print(patches.shape, np.allclose(patches[1], image[:16, 16:32].ravel()))   # True

A = np.zeros((6, 6))
for i, j in [(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 5), (5, 3)]:
    A[i, j] = A[j, i] = 1
At = A + np.eye(6); d = At.sum(axis=1)
M = At / np.sqrt(np.outer(d, d))
lam = np.linalg.eigvalsh(M)
print(round(float(lam[-1]), 6), bool(lam[0] > -1))               # 1.0 True
F = g.standard_normal((6, 4))
for layers in (1, 5, 50):
    Z = np.linalg.matrix_power(M, layers) @ F
    s = np.linalg.svd(Z, compute_uv=False)
    print(layers, round(float(s[0] ** 2 / (s ** 2).sum()), 3))   # towards rank one

block = 4 * 768 ** 2 + 2 * 768 * 3072
print(block, round((12 * block + 50_000 * 768) / 1e6, 1), "million")
