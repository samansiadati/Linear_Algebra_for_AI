# %% [markdown]
# # Linear Algebra for AI: Chapter 13, Principal Component Analysis
# ## Code Lab
#
# Companion code for Chapter 13. Requires Python 3.10+ and NumPy.
# Type the examples yourself, change them, and try to predict each output before you run the code.

# %% [markdown]
# ## Lab 1: PCA from scratch, two ways

# %%
import numpy as np

class PCA:
    def __init__(self, k, scale=False):
        self.k, self.scale = k, scale

    def fit(self, X):
        self.mean = X.mean(axis=0)
        self.std = X.std(axis=0, ddof=1) if self.scale else np.ones(X.shape[1])
        U, s, Vt = np.linalg.svd((X - self.mean) / self.std, full_matrices=False)
        var = s ** 2 / (len(X) - 1)
        self.components = Vt[:self.k]
        self.variance = var[:self.k]
        self.ratio = var[:self.k] / var.sum()
        return self

    def transform(self, X):
        return (X - self.mean) / self.std @ self.components.T

    def inverse(self, Z):
        return Z @ self.components * self.std + self.mean

X = np.array([[2.0, 1], [3, 4], [5, 4], [6, 7]])
model = PCA(1).fit(X)
v = model.components[0]
v = v * np.sign(v[0])
print(np.round(v, 3))                                   # [0.585 0.811]
print(np.round(model.variance, 3), np.round(model.ratio, 3))      # [8.883] [0.952]
print(np.round(model.inverse(model.transform(X)), 2))

lam = np.linalg.eigvalsh(np.cov(X, rowvar=False))[::-1]
print(np.round(lam, 3))                                 # [8.883 0.45 ]
err = np.sum((X - model.inverse(model.transform(X))) ** 2)
print(np.isclose(err, (len(X) - 1) * lam[1]))           # True

# %% [markdown]
# ## Lab 2: Properties of the components

# %%
rng = np.random.default_rng(0)
data = rng.standard_normal((500, 5)) @ rng.standard_normal((5, 5))
model = PCA(5).fit(data)
T = model.transform(data)
print(np.allclose(np.cov(T, rowvar=False), np.diag(model.variance)))     # True
print(np.isclose(model.variance.sum(), np.trace(np.cov(data, rowvar=False))))  # True

# random directions never beat the first component
W = rng.standard_normal((10000, 5))
W /= np.linalg.norm(W, axis=1, keepdims=True)
S = np.cov(data, rowvar=False)
print(bool(np.einsum("ij,jk,ik->i", W, S, W).max() <= model.variance[0] + 1e-9))  # True

# regression slopes against the principal slope
x1, x2 = X[:, 0] - 4, X[:, 1] - 4
print(round(float(x1 @ x2 / (x1 @ x1)), 3),
      round(float(v[1] / v[0]), 3),
      round(float(x2 @ x2 / (x1 @ x2)), 3))             # 1.2 1.387 1.5

# %% [markdown]
# ## Lab 3: Scaling matters

# %%
height = rng.normal(1.7, 0.1, 1000)                              # metres
weight = 70 + 60 * (height - 1.7) + rng.normal(0, 8, 1000)       # kilograms
for name, H in (("metres", height), ("millimetres", 1000 * height)):
    D = np.column_stack([H, weight])
    for scale in (False, True):
        m = PCA(1, scale).fit(D)
        print(f"{name:12s} scaled={scale!s:5s}", np.round(np.abs(m.components[0]), 3),
              np.round(m.ratio, 3))

# %% [markdown]
# ## Lab 4: How many components?

# %%
signal = rng.standard_normal((300, 3)) @ rng.standard_normal((3, 20))
D = signal + 0.5 * rng.standard_normal((300, 20))

def eigenvalues(M):
    return np.linalg.svd(M - M.mean(axis=0), compute_uv=False) ** 2 / (len(M) - 1)

lam = eigenvalues(D)
print(np.round(lam[:6], 2))
print(np.round(np.cumsum(lam)[:6] / lam.sum(), 3))

# parallel analysis: shuffle each column separately
null = np.array([eigenvalues(np.column_stack([rng.permutation(c) for c in D.T]))
                 for _ in range(50)])
above = lam > np.percentile(null, 95, axis=0)
print(int(np.argmin(above)))                            # leading components kept: 3

# held-out entries
hidden = rng.random(D.shape) < 0.1
for k in (1, 2, 3, 4, 6):
    Z = np.where(hidden, 0.0, D)
    for _ in range(100):
        mean = Z.mean(axis=0)
        U, s, Vt = np.linalg.svd(Z - mean, full_matrices=False)
        fit = mean + (U[:, :k] * s[:k]) @ Vt[:k]
        Z = np.where(hidden, fit, D)
    print(k, round(float(np.sqrt(np.mean((fit - D)[hidden] ** 2))), 3))

# %% [markdown]
# ## Lab 5: Anomaly detection

# %%
model = PCA(3).fit(D)
def residual(x):
    return np.linalg.norm(x - model.inverse(model.transform(x)), axis=1)

normal = rng.standard_normal((100, 3)) @ rng.standard_normal((3, 20))   # other relations
usual = signal[:100] + 0.5 * rng.standard_normal((100, 20))
threshold = np.percentile(residual(D), 99)
print(bool(np.mean(residual(usual) > threshold) < 0.1))                 # True
print(bool(np.mean(residual(normal) > threshold) > 0.5))                # True

# %% [markdown]
# ## Lab 6: Many features, and Oja's rule

# %%
F = rng.standard_normal((20, 5000))
Fc = F - F.mean(axis=0)
mu, U = np.linalg.eigh(Fc @ Fc.T)                       # a 20 x 20 problem
v1 = Fc.T @ U[:, -1] / np.sqrt(mu[-1])
direct = np.linalg.svd(Fc, full_matrices=False)[2][0]
print(round(float(abs(v1 @ direct)), 6))                # 1.0

data = rng.standard_normal((20000, 3)) @ np.diag([3.0, 1.0, 0.5])
w = np.ones(3) / np.sqrt(3)
for i, x in enumerate(data):
    t = w @ x
    w += 1.0 / (100 + i) * t * (x - t * w)
print(np.round(np.abs(w) / np.linalg.norm(w), 2))       # close to [1. 0. 0.]

# %% [markdown]
# ## Lab 7: Probabilistic and kernel PCA

# %%
lam = eigenvalues(D)
print(round(float(lam[3:].mean()), 2))                  # estimated noise variance, near 0.25

angle = rng.uniform(0, 2 * np.pi, 200)
radius = np.repeat([1.0, 3.0], 100)
rings = np.column_stack([radius * np.cos(angle), radius * np.sin(angle)])
rings += 0.05 * rng.standard_normal((200, 2))
K = np.exp(-((rings[:, None] - rings[None]) ** 2).sum(axis=2) / (2 * 1.0 ** 2))
C = np.eye(200) - 1 / 200
mu, U = np.linalg.eigh(C @ K @ C)
scores = U[:, ::-1][:, :4] * np.sqrt(mu[::-1][:4])
inner = radius == 1
for j in range(4):
    a, b = scores[inner, j], scores[~inner, j]
    gap = abs(a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2)
    print(j + 1, round(float(gap), 1))                  # one component separates the rings

# %% [markdown]
# ## Lab 8: When PCA discards what matters

# %%
n = 500
label = np.repeat([0, 1], n)
D2 = np.column_stack([rng.normal(0, 10, 2 * n),                  # large, useless
                      rng.normal(0, 0.5, 2 * n) + 2 * label])    # small, decisive
m = PCA(1).fit(D2)
z = m.transform(D2)[:, 0]
for name, score in (("first component", z), ("second feature", D2[:, 1])):
    guess = (score > score.mean()).astype(int)
    acc = max(np.mean(guess == label), np.mean(guess != label))
    print(f"{name:16s} accuracy {acc:.2f}")

# %% [markdown]
# ## Lab 9: Stability and noise

# %%
g = np.random.default_rng(7)
noise = g.standard_normal((400, 100))
lam = eigenvalues(noise)
print(round(float(lam.min()), 2), round(float(lam.max()), 2))   # near 0.25 and 2.25

for spike in (1.2, 4.0):                       # threshold is 1 + sqrt(0.25) = 1.5
    Y = noise.copy()
    Y[:, 0] *= np.sqrt(spike)
    direction = np.linalg.svd(Y - Y.mean(axis=0), full_matrices=False)[2][0]
    print(spike, round(float(abs(direction[0])), 2))     # overlap with the truth

# bootstrap: how stable is each direction?
base = PCA(4).fit(D).components
overlap = []
for _ in range(200):
    rows = g.integers(0, len(D), len(D))
    comp = PCA(4).fit(D[rows]).components
    overlap.append(np.abs(np.sum(comp * base, axis=1)))
print(np.round(np.median(overlap, axis=0), 2))
