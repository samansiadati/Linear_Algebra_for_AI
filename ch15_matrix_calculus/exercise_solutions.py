# %% [markdown]
# # Chapter 15: Solutions to the Lab Exercises (L1 to L6)
# Try each exercise yourself before reading the solution.

# %%
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")          # remove this line in a notebook to show plots inline
import matplotlib.pyplot as plt

os.makedirs("figures", exist_ok=True)
rng = np.random.default_rng(0)

def sigmoid(t):
    return 1 / (1 + np.exp(-t))

# %% [markdown]
# ## L1: level curves and the gradient field

# %%
f = lambda x, y: x ** 2 + 3 * y ** 2 + x * y
grad = lambda x, y: (2 * x + y, 6 * y + x)
g = np.linspace(-2, 2, 200)
X, Y = np.meshgrid(g, g)
a = np.linspace(-1.8, 1.8, 10)
U, V = np.meshgrid(a, a)
fig, ax = plt.subplots(figsize=(5, 5))
ax.contour(X, Y, f(X, Y), levels=15)
ax.quiver(U, V, *grad(U, V))
ax.set_aspect("equal")
fig.savefig("figures/ch15_gradient_field.png", dpi=150, bbox_inches="tight")

# %% [markdown]
# ## L2: forward against central differences

# %%
h = np.logspace(-13, 0, 200)
forward = np.abs((np.exp(1 + h) - np.e) / h - np.e)
central = np.abs((np.exp(1 + h) - np.exp(1 - h)) / (2 * h) - np.e)
fig, ax = plt.subplots(figsize=(5.5, 4))
ax.loglog(h, forward + 1e-17, label="forward"); ax.loglog(h, central + 1e-17, label="central")
ax.set_xlabel("h"); ax.set_ylabel("error"); ax.legend(); ax.grid(alpha=0.3)
fig.savefig("figures/ch15_differences.png", dpi=150, bbox_inches="tight")

# %% [markdown]
# ## L3: gradient descent against Newton

# %%
F = np.column_stack([np.ones(200), rng.standard_normal((200, 2))])
y = (rng.random(200) < sigmoid(F @ np.array([-0.5, 2.0, -1.0]))).astype(float)
nll = lambda w: np.sum(np.logaddexp(0, F @ w) - y * (F @ w))
grad_nll = lambda w: F.T @ (sigmoid(F @ w) - y)
step = 4 / np.linalg.norm(F, 2) ** 2                    # 1/L for logistic regression
for name, newton in (("gradient descent", False), ("Newton", True)):
    w = np.zeros(3)
    for it in range(1, 10000):
        g_w = grad_nll(w)
        if np.linalg.norm(g_w) < 1e-6:
            break
        if newton:
            p = sigmoid(F @ w)
            w = w - np.linalg.solve((F * (p * (1 - p))[:, None]).T @ F, g_w)
        else:
            w = w - step * g_w
    print(f"{name:16s} {it - 1:4d} steps, loss {nll(w):.4f}")

# %% [markdown]
# ## L4: gradient size per layer in a deep network

# %%
def layer_norms(kind, depth=30, width=50):
    g = np.random.default_rng(1)
    h = g.standard_normal(width)
    cache = []
    for _ in range(depth):
        W = g.standard_normal((width, width)) / np.sqrt(width)
        z = W @ h
        if kind == "sigmoid":
            h = sigmoid(z); cache.append((W, h * (1 - h), False))
        elif kind == "tanh":
            h = np.tanh(z); cache.append((W, 1 - h ** 2, False))
        else:                                            # residual tanh block
            t = np.tanh(z); h = h + 0.2 * t; cache.append((W, 0.2 * (1 - t ** 2), True))
    bar = g.standard_normal(width)
    norms = [np.linalg.norm(bar)]
    for W, slope, residual in reversed(cache):
        back = W.T @ (slope * bar)
        bar = bar + back if residual else back
        norms.append(np.linalg.norm(bar))
    return norms[::-1]

fig, ax = plt.subplots(figsize=(5.5, 4))
for kind in ("sigmoid", "tanh", "residual"):
    norms = layer_norms(kind)
    ax.semilogy(norms, label=kind)
    print(f"{kind:8s} gradient at the input / at the output: {norms[0] / norms[-1]:.1e}")
ax.set_xlabel("layer"); ax.set_ylabel("gradient norm"); ax.legend(); ax.grid(alpha=0.3)
fig.savefig("figures/ch15_gradient_flow.png", dpi=150, bbox_inches="tight")

# %% [markdown]
# ## L5: softmax cross-entropy in the small autodiff engine

# %%
class Node:
    def __init__(self, value, parents=()):
        self.value, self.parents = value, parents
        self.grad = np.zeros_like(value)

    def cross_entropy(self, target):
        z = self.value - self.value.max(axis=1, keepdims=True)
        logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
        rows = np.arange(len(target))
        def rule(g):
            d = np.exp(logp); d[rows, target] -= 1
            return g * d / len(target)
        return Node(np.array(-logp[rows, target].mean()), [(self, rule)])

Z = Node(rng.standard_normal((5, 3)))
target = np.array([0, 2, 1, 1, 0])
L = Z.cross_entropy(target)
analytic = L.parents[0][1](1.0)
numeric = np.zeros_like(Z.value)
for i in np.ndindex(Z.value.shape):
    d = np.zeros_like(Z.value); d[i] = 1e-5
    numeric[i] = (Node(Z.value + d).cross_entropy(target).value
                  - Node(Z.value - d).cross_entropy(target).value) / 2e-5
print(np.allclose(analytic, numeric, atol=1e-8))

# %% [markdown]
# ## L6 (challenge): the largest Hessian eigenvalue of a small network
# The network and data follow Lab 6.

# %%
g = np.random.default_rng(1)
n = 200
angle = g.uniform(0, 2 * np.pi, 2 * n)
radius = np.concatenate([g.uniform(0, 1, n), g.uniform(1.5, 2.5, n)])
P = np.column_stack([radius * np.cos(angle), radius * np.sin(angle)])
T = np.repeat([0, 1], n)
shapes = [(2, 8), (8,), (8, 2), (2,)]

def gradient(theta):
    parts, start = [], 0
    for s in shapes:
        size = int(np.prod(s))
        parts.append(theta[start:start + size].reshape(s)); start += size
    W1, b1, W2, b2 = parts
    H = np.tanh(P @ W1 + b1)
    Z = H @ W2 + b2
    Z = Z - Z.max(axis=1, keepdims=True)
    p = np.exp(Z); p /= p.sum(axis=1, keepdims=True)
    p[np.arange(len(T)), T] -= 1; p /= len(T)
    Z1_bar = (p @ W2.T) * (1 - H ** 2)
    return np.concatenate([(P.T @ Z1_bar).ravel(), Z1_bar.sum(0), (H.T @ p).ravel(), p.sum(0)])

size = sum(int(np.prod(s)) for s in shapes)
theta = 0.5 * g.standard_normal(size)
for _ in range(2000):
    theta -= 0.5 * gradient(theta)
hvp = lambda v: (gradient(theta + 1e-5 * v) - gradient(theta - 1e-5 * v)) / 2e-5
v = g.standard_normal(size); v /= np.linalg.norm(v)
for _ in range(100):
    w = hvp(v); v = w / np.linalg.norm(w)
full = np.column_stack([hvp(e) for e in np.eye(size)])
print(f"power iteration {v @ hvp(v):.5f}   largest eigenvalue "
      f"{np.linalg.eigvalsh((full + full.T) / 2)[-1]:.5f}")
