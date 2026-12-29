# %% [markdown]
# # Linear Algebra for AI: Chapter 8, Linear Transformations
# ## Code Lab
#
# Companion code for Chapter 8. Requires Python 3.10+ and NumPy.
# Type the examples yourself, change them, and try to predict each output before you run the code.

# %% [markdown]
# ## Lab 1: The gallery

# %%
import numpy as np

def scaling(a, b):
    return np.array([[a, 0.0], [0.0, b]])

def rotation(t):
    return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])

def reflection(t):
    return np.array([[np.cos(2*t), np.sin(2*t)], [np.sin(2*t), -np.cos(2*t)]])

def shear(k):
    return np.array([[1.0, k], [0.0, 1.0]])

def clean(a):
    return np.round(a, 6) + 0.0          # hide tiny rounding errors and -0.0

x = np.array([2.0, 1.0])
for name, M in (("scale", scaling(2, 3)), ("rotate", rotation(np.pi / 2)),
                ("reflect", reflection(np.pi / 4)), ("shear", shear(1)),
                ("project", scaling(1, 0))):
    print(f"{name:8s}", clean(M @ x), "det =", clean(np.linalg.det(M)))
# scale    [4. 3.] det = 6.0
# rotate   [-1.  2.] det = 1.0
# reflect  [1. 2.] det = -1.0
# shear    [3. 1.] det = 1.0
# project  [2. 0.] det = 0.0

# %%
def matrix_of(T, n):
    return np.column_stack([T(e) for e in np.eye(n)])

def T(v):
    x, y = v
    return np.array([2*x - y, x + 3*y, y])

A = matrix_of(T, 2)
print(A)
print(np.allclose(A @ np.array([3.0, 2.0]), T(np.array([3.0, 2.0]))))   # True

def bad(v):
    return v + 1.0                        # a translation is not linear

M = matrix_of(bad, 2)
print(np.allclose(M @ x, bad(x)))         # False

# %% [markdown]
# ## Lab 2: Composition

# %%
H, R = shear(1), rotation(np.pi / 2)
print(clean(R @ H))
print(clean(H @ R))

a, b = 0.3, 1.1
print(np.allclose(reflection(b) @ reflection(a), rotation(2 * (b - a))))   # True

theta = 0.7
S1 = shear(-np.tan(theta / 2))
S2 = np.array([[1.0, 0.0], [np.sin(theta), 1.0]])
print(np.allclose(S1 @ S2 @ S1, rotation(theta)))                          # True

# repeated rounding: 360 rotations of one degree
M = np.eye(2)
for _ in range(360):
    M = rotation(np.radians(1)) @ M
print(np.allclose(M, np.eye(2)), np.abs(M - np.eye(2)).max() < 1e-12)      # True True

# %% [markdown]
# ## Lab 3: Three dimensions and homogeneous coordinates

# %%
def rodrigues(axis, t):
    k = np.asarray(axis, dtype=float)
    k = k / np.linalg.norm(k)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K

R = rodrigues([1, 1, 1], 2 * np.pi / 3)
print(clean(R))
print(np.allclose(R.T @ R, np.eye(3)), clean(np.linalg.det(R)))    # True 1.0
print(np.allclose(np.linalg.matrix_power(R, 3), np.eye(3)))        # True

def translate(tx, ty):
    return np.array([[1.0, 0, tx], [0, 1.0, ty], [0, 0, 1.0]])

def embed(A):
    M = np.eye(3); M[:2, :2] = A
    return M

M = translate(2, 1) @ embed(rotation(np.pi / 2)) @ translate(-2, -1)
print(clean(M @ np.array([3.0, 1.0, 1.0])))                        # [2. 2. 1.]

# %% [markdown]
# ## Lab 4: Change of basis

# %%
B = np.array([[2.0, 1.0], [1.0, 1.0]])
x = np.array([5.0, 3.0])
c = np.linalg.solve(B, x)                 # coordinates: solve, do not invert
print(clean(c))                           # [2. 1.]

A = np.array([[2.0, 1.0], [1.0, 2.0]])
B = np.array([[1.0, 1.0], [1.0, -1.0]])
D = np.linalg.solve(B, A @ B)
print(clean(D))
for f in (np.linalg.det, np.trace, np.linalg.matrix_rank):
    print(f.__name__, clean(f(A)), clean(f(D)))

P10 = B @ np.diag(np.diag(D) ** 10) @ np.linalg.inv(B)
print(np.allclose(P10, np.linalg.matrix_power(A, 10)))             # True
print(np.linalg.matrix_power(A, 10).astype(int))

Dm = np.diag([1.0, 2.0, 3.0], k=1)        # derivative on cubic polynomials
p = np.array([5.0, -1.0, 4.0, 2.0])       # 5 - t + 4t^2 + 2t^3
print(Dm @ p)                             # [-1.  8.  6.  0.]
print(np.linalg.matrix_rank(Dm), np.allclose(np.linalg.matrix_power(Dm, 4), 0))

# %% [markdown]
# ## Lab 5: Rotate, stretch, rotate

# %%
U, s, Vt = np.linalg.svd(shear(1))
print(np.round(s, 4))                                  # [1.618 0.618]
print(np.allclose(U @ np.diag(s) @ Vt, shear(1)))      # True

t = np.linspace(0, 2 * np.pi, 100001)
circle = np.vstack([np.cos(t), np.sin(t)])
A = np.array([[3.0, 1.0], [1.0, 2.0]])
radii = np.linalg.norm(A @ circle, axis=0)
sv = np.linalg.svd(A, compute_uv=False)
print(np.round([radii.max(), radii.min()], 4), np.round(sv, 4))
print(np.isclose(sv.prod(), abs(np.linalg.det(A))))    # True

# %% [markdown]
# ## Lab 6: Transformations in AI

# %%
X = np.array([[0, 0, 1, 1], [0, 1, 0, 1]], dtype=float)
W = np.ones((2, 2)); b = np.array([[0.0], [-1.0]])
hidden = np.maximum(W @ X + b, 0)
print(np.array([1.0, -2.0]) @ hidden)                  # [0. 1. 1. 0.]

def warp(img, A):
    """Apply the linear map A about the centre (nearest-neighbour sampling)."""
    h, w = img.shape
    centre = np.array([[(w - 1) / 2], [(h - 1) / 2]])
    ys, xs = np.mgrid[0:h, 0:w]
    out_xy = np.vstack([xs.ravel(), ys.ravel()]) - centre
    src = np.rint(np.linalg.solve(A, out_xy) + centre).astype(int)
    ok = (src[0] >= 0) & (src[0] < w) & (src[1] >= 0) & (src[1] < h)
    out = np.zeros(h * w)
    out[ok] = img[src[1, ok], src[0, ok]]
    return out.reshape(h, w)

img = np.arange(16.0).reshape(4, 4)
print(warp(img, rotation(np.pi / 2)))
# image rows run downwards, so a positive angle looks clockwise on screen

n = 6
kernel = np.array([2.0, -1.0, 0.0, 0.0, 0.0, -1.0])
C = np.column_stack([np.roll(kernel, j) for j in range(n)])
S = np.roll(np.eye(n), 1, axis=0)
print(np.allclose(C @ S, S @ C))                       # True
