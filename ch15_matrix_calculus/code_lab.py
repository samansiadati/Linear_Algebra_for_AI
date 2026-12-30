# %% [markdown]
# # Linear Algebra for AI: Chapter 15, Matrix Calculus
# ## Code Lab
#
# Companion code for Chapter 15. Requires Python 3.10+ and NumPy.
# Type the examples yourself, change them, and try to predict each output before you run the code.

# %% [markdown]
# ## Lab 1: A numerical gradient checker

# %%
import numpy as np

def num_grad(f, x, h=1e-5):
    """Central-difference gradient of a scalar function of an array."""
    g = np.zeros_like(x, dtype=float)
    for i in np.ndindex(x.shape):
        old = x[i]
        x[i] = old + h; up = f(x)
        x[i] = old - h; down = f(x)
        x[i] = old
        g[i] = (up - down) / (2 * h)
    return g

def close(a, b, tol=1e-6):
    return bool(np.linalg.norm(a - b) <= tol * (1 + np.linalg.norm(a) + np.linalg.norm(b)))

f = lambda v: v[0] ** 2 * v[1] + v[1] ** 3
p = np.array([1.0, 2.0])
print(np.round(num_grad(f, p), 6))                       # [ 4. 13.]

rng = np.random.default_rng(0)
A = rng.standard_normal((5, 3)); b = rng.standard_normal(5); x = rng.standard_normal(3)
M = rng.standard_normal((3, 3))
print(close(num_grad(lambda x: x @ M @ x, x), (M + M.T) @ x))                 # True
print(close(num_grad(lambda x: np.sum((A @ x - b) ** 2), x), 2 * A.T @ (A @ x - b)))
print(close(num_grad(np.linalg.norm, x), x / np.linalg.norm(x)))              # True

# %% [markdown]
# ## Lab 2: Jacobians

# %%
def num_jacobian(f, x, h=1e-5):
    columns = []
    for i in range(len(x)):
        e = np.zeros_like(x); e[i] = h
        columns.append((f(x + e) - f(x - e)) / (2 * h))
    return np.column_stack(columns)

def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()

z = np.array([1.0, 2.0, 0.5])
p = softmax(z)
J = np.diag(p) - np.outer(p, p)
print(close(num_jacobian(softmax, z), J))                          # True
print(np.allclose(J @ np.ones(3), 0), bool(np.linalg.eigvalsh(J).min() > -1e-12))

polar = lambda v: np.array([v[0] * np.cos(v[1]), v[0] * np.sin(v[1])])
print(round(float(np.linalg.det(num_jacobian(polar, np.array([2.5, 0.7])))), 6))   # 2.5

# %% [markdown]
# ## Lab 3: Matrix gradients

# %%
a, c = rng.standard_normal(3), rng.standard_normal(4)
X = rng.standard_normal((3, 4))
print(close(num_grad(lambda X: a @ X @ c, X), np.outer(a, c)))           # True

D, Y = rng.standard_normal((10, 3)), rng.standard_normal((10, 2))
W = rng.standard_normal((3, 2))
loss = lambda W: np.sum((D @ W - Y) ** 2)
print(close(num_grad(loss, W), 2 * D.T @ (D @ W - Y)))                   # True

S = rng.standard_normal((4, 4)); S = S @ S.T + 4 * np.eye(4)
logdet = lambda S: np.linalg.slogdet(S)[1]
print(close(num_grad(logdet, S), np.linalg.inv(S).T))                    # True

top = lambda S: np.linalg.eigvalsh((S + S.T) / 2)[-1]
v = np.linalg.eigh(S)[1][:, -1]
print(close(num_grad(top, S), np.outer(v, v)))                           # True
spec = lambda X: np.linalg.norm(X, 2)
U, s, Vt = np.linalg.svd(X)
print(close(num_grad(spec, X), np.outer(U[:, 0], Vt[0])))                # True

# %% [markdown]
# ## Lab 4: Newton's method for logistic regression

# %%
def sigmoid(t):
    return 1 / (1 + np.exp(-t))

n = 200
F = np.column_stack([np.ones(n), rng.standard_normal((n, 2))])
labels = (rng.random(n) < sigmoid(F @ np.array([-0.5, 2.0, -1.0]))).astype(float)

def nll(w):
    z = F @ w
    return float(np.sum(np.logaddexp(0, z) - labels * z))       # safe formula

w = np.zeros(3)
for it in range(6):
    p = sigmoid(F @ w)
    grad = F.T @ (p - labels)
    H = (F * (p * (1 - p))[:, None]).T @ F
    print(it, round(nll(w), 4), f"{np.linalg.norm(grad):.1e}")
    w -= np.linalg.solve(H, grad)
print(close(num_grad(nll, w.copy()), F.T @ (sigmoid(F @ w) - labels), 1e-5))

# %% [markdown]
# ## Lab 5: The hand example, and a Hessian--vector product

# %%
x = np.array([1.0, 2.0]); W1 = np.array([[1.0, -1.0], [0.5, 0.5]])
w2 = np.array([2.0, 1.0]); target = 3.0
z1 = W1 @ x; h = np.maximum(z1, 0); out = w2 @ h
e = out - target
h_bar = e * w2
z_bar = h_bar * (z1 > 0)
print(float(out), float(0.5 * e ** 2))                   # 1.5 1.125
print(e * h + 0.0)                                       # gradient of w2
print(np.outer(z_bar, x) + 0.0)                          # gradient of W1

grad = lambda w: F.T @ (sigmoid(F @ w) - labels)
v = rng.standard_normal(3)
p = sigmoid(F @ w)
exact = F.T @ ((p * (1 - p)) * (F @ v))
approx = (grad(w + 1e-5 * v) - grad(w - 1e-5 * v)) / 2e-5
print(close(exact, approx))                              # True

# %% [markdown]
# ## Lab 6: A network trained by backpropagation

# %%
g = np.random.default_rng(1)
n = 200
angle = g.uniform(0, 2 * np.pi, 2 * n)
radius = np.concatenate([g.uniform(0, 1, n), g.uniform(1.5, 2.5, n)])
P = np.column_stack([radius * np.cos(angle), radius * np.sin(angle)])
T = np.repeat([0, 1], n)

def forward_backward(params, X, T):
    W1, b1, W2, b2 = params
    Z1 = X @ W1 + b1
    H = np.tanh(Z1)
    Z2 = H @ W2 + b2
    Z2 = Z2 - Z2.max(axis=1, keepdims=True)
    logp = Z2 - np.log(np.exp(Z2).sum(axis=1, keepdims=True))
    loss = -logp[np.arange(len(T)), T].mean()
    Z2_bar = np.exp(logp); Z2_bar[np.arange(len(T)), T] -= 1; Z2_bar /= len(T)
    H_bar = Z2_bar @ W2.T
    Z1_bar = H_bar * (1 - H ** 2)
    grads = [X.T @ Z1_bar, Z1_bar.sum(axis=0), H.T @ Z2_bar, Z2_bar.sum(axis=0)]
    return loss, grads, Z2

params = [0.5 * g.standard_normal((2, 8)), np.zeros(8),
          0.5 * g.standard_normal((8, 2)), np.zeros(2)]
_, grads, _ = forward_backward(params, P[:20], T[:20])
for k in range(4):
    f_k = lambda q: forward_backward(params[:k] + [q] + params[k + 1:], P[:20], T[:20])[0]
    print(close(num_grad(f_k, params[k].copy()), grads[k]), end=" ")
print()

for step in range(2001):
    loss, grads, logits = forward_backward(params, P, T)
    if step % 500 == 0:
        print(step, round(float(loss), 3), float(np.mean(logits.argmax(axis=1) == T)))
    params = [q - 0.5 * dq for q, dq in zip(params, grads)]

# %% [markdown]
# ## Lab 7: A tiny automatic differentiation engine

# %%
class Node:
    def __init__(self, value, parents=()):
        self.value, self.parents = value, parents      # parents: (node, backward rule)
        self.grad = np.zeros_like(value)

    def __matmul__(self, other):
        return Node(self.value @ other.value,
                    [(self, lambda g: g @ other.value.T),
                     (other, lambda g: self.value.T @ g)])

    def __sub__(self, other):
        return Node(self.value - other.value, [(self, lambda g: g), (other, lambda g: -g)])

    def relu(self):
        return Node(np.maximum(self.value, 0), [(self, lambda g: g * (self.value > 0))])

    def sum_squares(self):
        return Node(np.sum(self.value ** 2), [(self, lambda g: 2 * g * self.value)])

    def backward(self):
        order, seen = [], set()
        def visit(node):
            if id(node) not in seen:
                seen.add(id(node))
                for parent, _ in node.parents:
                    visit(parent)
                order.append(node)
        visit(self)
        self.grad = np.ones_like(self.value)
        for node in reversed(order):
            for parent, rule in node.parents:
                parent.grad = parent.grad + rule(node.grad)

X_in = Node(rng.standard_normal((6, 3))); Y_in = Node(rng.standard_normal((6, 1)))
A1 = Node(rng.standard_normal((3, 4))); A2 = Node(rng.standard_normal((4, 1)))
L = ((X_in @ A1).relu() @ A2 - Y_in).sum_squares()
L.backward()
def value(M):
    return np.sum((np.maximum(X_in.value @ M, 0) @ A2.value - Y_in.value) ** 2)
print(close(num_grad(value, A1.value.copy()), A1.grad, 1e-5))          # True

# %% [markdown]
# ## Lab 8: Further gradient rules

# %%
g = np.random.default_rng(8)

# matrix factorization
M = g.standard_normal((6, 5)); P = g.standard_normal((6, 2)); Q = g.standard_normal((5, 2))
E = M - P @ Q.T
print(close(num_grad(lambda P: np.sum((M - P @ Q.T) ** 2), P), -2 * E @ Q),
      close(num_grad(lambda Q: np.sum((M - P @ Q.T) ** 2), Q), -2 * E.T @ P))

# through a linear solve
A = g.standard_normal((4, 4)) + 4 * np.eye(4)
b, c = g.standard_normal(4), g.standard_normal(4)
x = np.linalg.solve(A, b)
b_bar = np.linalg.solve(A.T, c)
print(close(num_grad(lambda b: c @ np.linalg.solve(A, b), b), b_bar),
      close(num_grad(lambda A: c @ np.linalg.solve(A, b), A), -np.outer(b_bar, x)))

# layer normalization
def normalize(x):
    return (x - x.mean()) / x.std()
x = g.standard_normal(6); w = g.standard_normal(6)
z = normalize(x)
u = w - (z @ w) / len(x) * z
x_bar = (u - u.mean()) / x.std()
print(close(num_grad(lambda x: w @ normalize(x), x), x_bar))

# attention
Q, K, V = (g.standard_normal((3, 4)) for _ in range(3))
W = g.standard_normal((3, 4))
def attention(Q, K, V):
    S = Q @ K.T / 2.0
    E = np.exp(S - S.max(axis=1, keepdims=True))
    return E / E.sum(axis=1, keepdims=True), S
def loss(Q, K, V):
    return np.sum(W * (attention(Q, K, V)[0] @ V))
P = attention(Q, K, V)[0]
V_bar = P.T @ W
P_bar = W @ V.T
S_bar = P * (P_bar - np.sum(P * P_bar, axis=1, keepdims=True))
print(close(num_grad(lambda V: loss(Q, K, V), V), V_bar),
      close(num_grad(lambda Q: loss(Q, K, V), Q), S_bar @ K / 2.0),
      close(num_grad(lambda K: loss(Q, K, V), K), S_bar.T @ Q / 2.0))

# the Kronecker identity (column stacking)
A, X, B = g.standard_normal((2, 3)), g.standard_normal((3, 4)), g.standard_normal((4, 2))
vec = lambda M: M.flatten(order="F")
print(np.allclose(vec(A @ X @ B), np.kron(B.T, A) @ vec(X)))
