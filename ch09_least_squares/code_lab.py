# %% [markdown]
# # Linear Algebra for AI: Chapter 9, Least Squares and the Pseudoinverse
# ## Code Lab
#
# Companion code for Chapter 9. Requires Python 3.10+ and NumPy.
# Type the examples yourself, change them, and try to predict each output before you run the code.

# %% [markdown]
# ## Lab 1: Fitting a line three ways

# %%
import numpy as np

x = np.array([1.0, 2, 3, 4, 5]); y = np.array([2.0, 3, 5, 4, 6])
X = np.column_stack([np.ones_like(x), x])

w_normal = np.linalg.solve(X.T @ X, X.T @ y)
Q, R = np.linalg.qr(X)
w_qr = np.linalg.solve(R, Q.T @ y)
w_lstsq = np.linalg.lstsq(X, y, rcond=None)[0]
for w in (w_normal, w_qr, w_lstsq):
    print(np.round(w, 6))                        # [1.3 0.9] three times

res = y - X @ w_lstsq
ssr = res @ res
sst = np.sum((y - y.mean()) ** 2)
print(np.round(res, 6))                          # [-0.2 -0.1  1.  -0.9  0.2]
print(round(float(ssr), 6), round(float(1 - ssr / sst), 6))      # 1.9 0.81
print(np.allclose(X.T @ res, 0))                 # True

H = X @ np.linalg.solve(X.T @ X, X.T)
print(np.round(np.diag(H), 6))                   # [0.6 0.3 0.2 0.3 0.6]

# %% [markdown]
# ## Lab 2: Conditioning and gradient descent

# %%
eps = 1e-8
A = np.array([[1, 1], [eps, 0], [0, eps]])
b = A @ np.array([1.0, 1.0])
try:
    print(np.linalg.solve(A.T @ A, A.T @ b))
except np.linalg.LinAlgError as err:
    print("normal equations:", err)              # Singular matrix
print(np.round(np.linalg.lstsq(A, b, rcond=None)[0], 6))         # [1. 1.]

def gradient_descent(A, b, steps, eta=None):
    if eta is None:
        eta = 1.0 / np.linalg.norm(A, 2) ** 2
    x = np.zeros(A.shape[1])
    for _ in range(steps):
        x -= eta * A.T @ (A @ x - b)
    return x

rng = np.random.default_rng(0)
for scale in (1.0, 10.0):
    A = rng.standard_normal((100, 3)) * np.array([1.0, 1.0, scale])
    x_true = np.array([1.0, -2.0, 0.5])
    b = A @ x_true
    err = np.linalg.norm(gradient_descent(A, b, 100) - x_true)
    print(f"cond = {np.linalg.cond(A):5.1f}   error after 100 steps = {err:.1e}")

# %% [markdown]
# ## Lab 3: Minimum norm and the pseudoinverse

# %%
A = np.array([[1.0, 1.0, 1.0]]); b = np.array([6.0])
print(np.round(np.linalg.pinv(A) @ b, 6))        # [2. 2. 2.]
print(np.round(gradient_descent(A, b, 50), 6))   # [2. 2. 2.]

M = np.ones((2, 2))
G = np.linalg.pinv(M)
print(np.round(G, 6))                            # all entries 0.25
print(np.round(G @ np.array([1.0, 3.0]), 6))     # [1. 1.]
print(np.allclose(M @ G @ M, M), np.allclose(G @ M @ G, G),
      np.allclose((M @ G).T, M @ G), np.allclose((G @ M).T, G @ M))   # True x 4

def pinv_svd(A, rtol=1e-12):
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    inv = np.array([1 / v if v > rtol * s.max() else 0.0 for v in s])
    return Vt.T @ np.diag(inv) @ U.T

B = rng.standard_normal((6, 2)) @ rng.standard_normal((2, 4))     # rank 2
print(np.allclose(pinv_svd(B), np.linalg.pinv(B, rcond=1e-12)))   # True

# %% [markdown]
# ## Lab 4: Ridge regression

# %%
def ridge(X, y, lam):
    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ y)

X = np.diag([3.0, 0.1]); y = np.array([3.0, 0.1])
print(np.round(ridge(X, y, 0.1), 4))             # [0.989  0.0909]

rng = np.random.default_rng(1)
t = rng.standard_normal(50)
X = np.column_stack([t, t + 0.001 * rng.standard_normal(50)])   # nearly identical
y = 2 * t + 0.1 * rng.standard_normal(50)
for lam in (0.0, 0.01, 1.0):
    w = ridge(X, y, lam)
    print(lam, np.round(w, 2), "sum", round(float(w.sum()), 2))

lam = 0.5
primal = ridge(X, y, lam)
dual = X.T @ np.linalg.solve(X @ X.T + lam * np.eye(len(y)), y)
augmented = np.linalg.lstsq(np.vstack([X, np.sqrt(lam) * np.eye(2)]),
                            np.concatenate([y, np.zeros(2)]), rcond=None)[0]
print(np.allclose(primal, dual), np.allclose(primal, augmented))       # True True

# %% [markdown]
# ## Lab 5: Polynomial degree and leave-one-out

# %%
rng = np.random.default_rng(2)
def target(x): return np.sin(2 * np.pi * x)
x = np.sort(rng.random(20)); y = target(x) + 0.2 * rng.standard_normal(20)
x_test = np.linspace(x.min(), x.max(), 200)

def features(x, degree):
    return np.polynomial.legendre.legvander(2 * x - 1, degree)

for degree in (1, 3, 5, 9, 15):
    F = features(x, degree)
    w = np.linalg.lstsq(F, y, rcond=None)[0]
    train = np.mean((F @ w - y) ** 2)
    test = np.mean((features(x_test, degree) @ w - target(x_test)) ** 2)
    print(f"degree {degree:2d}   train {train:.3f}   test {test:.3f}")

# leave-one-out from one fit, checked by refitting
F = features(x, 3)
H = F @ np.linalg.solve(F.T @ F, F.T)
short = (y - H @ y) / (1 - np.diag(H))
slow = []
for i in range(len(x)):
    keep = np.arange(len(x)) != i
    w = np.linalg.lstsq(F[keep], y[keep], rcond=None)[0]
    slow.append(y[i] - F[i] @ w)
print(np.allclose(short, slow))                  # True

# %% [markdown]
# ## Lab 6: Double descent

# %%
def experiment(p, seed, n=40, d=10, noise=0.3):
    rng = np.random.default_rng(seed)
    beta = rng.standard_normal(d) / np.sqrt(d)
    X, X_test = rng.standard_normal((n, d)), rng.standard_normal((1000, d))
    y = X @ beta + noise * rng.standard_normal(n)
    W = rng.standard_normal((d, p)) / np.sqrt(d)          # fixed random layer
    F, F_test = np.maximum(X @ W, 0), np.maximum(X_test @ W, 0)
    w = np.linalg.pinv(F) @ y                             # minimum-norm fit
    return np.mean((F_test @ w - X_test @ beta) ** 2)

for p in (5, 20, 35, 40, 45, 80, 1000):
    print(p, round(float(np.median([experiment(p, s) for s in range(50)])), 3))

# %% [markdown]
# ## Lab 7: Uncertainty, constraints, and classification

# %%
x = np.array([1.0, 2, 3, 4, 5]); y = np.array([2.0, 3, 5, 4, 6])
X = np.column_stack([np.ones_like(x), x])
w = np.linalg.lstsq(X, y, rcond=None)[0]
s2 = np.sum((y - X @ w) ** 2) / (len(y) - 2)
print(np.round(np.sqrt(s2 * np.diag(np.linalg.inv(X.T @ X))), 3))   # [0.835 0.252]

# Frisch-Waugh-Lovell: the slope from residuals
Z = X[:, :1]
M = np.eye(5) - Z @ np.linalg.pinv(Z)
print(round(float((M @ x) @ (M @ y) / ((M @ x) @ (M @ x))), 6))     # 0.9

# equality-constrained least squares through one linear system
A, b = np.eye(2), np.array([3.0, 1.0])
C, d = np.array([[1.0, 1.0]]), np.array([2.0])
K = np.block([[A.T @ A, C.T], [C, np.zeros((1, 1))]])
print(np.round(np.linalg.solve(K, np.concatenate([A.T @ b, d])), 6))  # [2. 0. 1.]

# a least-squares classifier for three clusters
rng = np.random.default_rng(3)
centres = np.array([[0.0, 0.0], [4.0, 0.0], [0.0, 4.0]])
labels = rng.integers(0, 3, 300)
P = centres[labels] + rng.standard_normal((300, 2))
F = np.column_stack([np.ones(300), P])
W = np.linalg.lstsq(F, np.eye(3)[labels], rcond=None)[0]
accuracy = np.mean(np.argmax(F @ W, axis=1) == labels)
print(W.shape, bool(accuracy > 0.9))                                # (3, 3) True
