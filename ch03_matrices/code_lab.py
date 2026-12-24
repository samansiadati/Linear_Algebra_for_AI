# %% [markdown]
# # Linear Algebra for AI: Chapter 3, Matrices and Matrix Operations
# ## Code Lab
#
# Companion code for Chapter 3. Requires Python 3.10+ and NumPy.
# Type the examples yourself, change them, and try to predict each output before you run the code.

# %%
import time
import numpy as np

# %% [markdown]
# ## Lab 1: Creating matrices, shapes, and elementwise operations

# %%
A = np.array([[1, 2, 3],
              [4, 5, 6]], dtype=float)
print(A.shape, A.ndim, A.dtype)        # (2, 3) 2 float64
print(A[0], A[:, 1], A[1, 2])          # [1. 2. 3.] [2. 5.] 6.0   (row 0, column 1, entry a_23)
print(A.T.shape)                       # (3, 2)

B = np.array([[10, 20, 30],
              [1, 1, 1]], dtype=float)
print(A + B)                           # [[11. 22. 33.] [ 5.  6.  7.]]
print(2 * A)                           # [[ 2.  4.  6.] [ 8. 10. 12.]]
print(A * B)                           # [[10. 40. 90.] [ 4.  5.  6.]]  elementwise (Hadamard)!

try:
    A @ B                              # (2x3) times (2x3): inner dimensions 3 and 2 differ
except ValueError as err:
    print("ValueError:", err)

# %% [markdown]
# Vectors in NumPy have one axis; a column vector has two. This matters for transposes and broadcasting.

# %%
v = np.array([1.0, 2.0, 3.0])
print(v.shape, v.T.shape, v.reshape(-1, 1).shape)   # (3,) (3,) (3, 1) : transposing a 1-D array does nothing
print(v @ v, (v.reshape(-1, 1) @ v.reshape(1, -1)).shape)   # 14.0 (3, 3) : inner product vs outer product

img = np.arange(12).reshape(3, 4)       # a tiny 3x4 "image"
print(img.reshape(-1))                  # [ 0  1  2  3  4  5  6  7  8  9 10 11] : flattened to a vector

# %% [markdown]
# ## Lab 2: Matrix-vector and matrix-matrix multiplication

# %%
x = np.array([2.0, -1.0, 1.0])
rows = np.array([A[i] @ x for i in range(A.shape[0])])          # row view: dot products
cols = sum(x[j] * A[:, j] for j in range(A.shape[1]))           # column view: combination of columns
print(rows, cols, A @ x)               # [3. 9.] [3. 9.] [3. 9.]

# %% [markdown]
# Matrix multiplication from the definition, and the four ways of looking at it.

# %%
def matmul_loops(A, B):
    m, n = A.shape
    n2, p = B.shape
    if n != n2:
        raise ValueError(f"inner dimensions differ: {n} and {n2}")
    C = np.zeros((m, p))
    for i in range(m):
        for j in range(p):
            for k in range(n):
                C[i, j] += A[i, k] * B[k, j]
    return C

A = np.array([[1, 2, 3], [4, 5, 6]], dtype=float)
B = np.array([[1, 0], [0, 1], [1, 1]], dtype=float)
C = A @ B
print(C)                                                         # [[ 4.  5.] [10. 11.]]
print(np.allclose(C, matmul_loops(A, B)))                        # True
col_view = np.column_stack([A @ B[:, j] for j in range(2)])      # columns of AB
row_view = np.vstack([A[i] @ B for i in range(2)])               # rows of AB
outer = sum(np.outer(A[:, k], B[k]) for k in range(3))           # sum of outer products
print(np.allclose(C, col_view), np.allclose(C, row_view), np.allclose(C, outer))   # True True True
print((B @ A).shape)                                             # (3, 3) : AB and BA need not even have the same shape

# %% [markdown]
# Matrix multiplication is not commutative, but it is associative.

# %%
M = np.array([[1, 2], [3, 4]], dtype=float)
P = np.array([[0, 1], [1, 0]], dtype=float)
print(M @ P)                           # [[2. 1.] [4. 3.]]  swaps the columns of M
print(P @ M)                           # [[3. 4.] [1. 2.]]  swaps the rows of M

rng = np.random.default_rng(0)
X, Y, Z = rng.standard_normal((3, 4, 4))
print(np.allclose((X @ Y) @ Z, X @ (Y @ Z)))                     # True

# %% [markdown]
# Associativity lets us choose the cheapest order. For a vector v, (AB)v and A(Bv) are equal but cost very different amounts.

# %%
n = 1500
A, B = rng.standard_normal((2, n, n))
v = rng.standard_normal(n)

t0 = time.perf_counter(); r1 = (A @ B) @ v; t1 = time.perf_counter()
r2 = A @ (B @ v);                          t2 = time.perf_counter()
print(np.allclose(r1, r2))                                       # True
print(f"(AB)v: {t1 - t0:.3f} s    A(Bv): {t2 - t1:.5f} s")        # the second order is far cheaper

# %% [markdown]
# Triple loops in Python versus NumPy on 100 x 100 matrices.

# %%
A, B = rng.standard_normal((2, 100, 100))
t0 = time.perf_counter(); C1 = matmul_loops(A, B); t1 = time.perf_counter()
C2 = A @ B;                                        t2 = time.perf_counter()
print(np.allclose(C1, C2))                                       # True
print(f"loops {t1 - t0:.3f} s, numpy {t2 - t1:.5f} s")           # NumPy: orders of magnitude faster

# %% [markdown]
# ## Lab 3: Transpose, special matrices, and block matrices

# %%
rng = np.random.default_rng(0)
A = rng.standard_normal((3, 4))
B = rng.standard_normal((4, 2))
print(np.allclose((A @ B).T, B.T @ A.T))          # True : the order reverses
G = A.T @ A
print(G.shape, np.allclose(G, G.T))               # (4, 4) True : A^T A is symmetric

M = np.array([[1, 2], [3, 4], [5, 6]], dtype=float)
print(M.T @ M)                                    # [[35. 44.] [44. 56.]]
print(M[:, 0] @ M[:, 1])                          # 44.0 : entry (1,2) is the dot product of columns 1 and 2

# %% [markdown]
# Diagonal, permutation, triangular, and rank-one matrices.

# %%
D = np.diag([2.0, 3.0])
A2 = np.array([[1.0, 2.0], [3.0, 4.0]])
print(D @ A2)                                     # [[ 2.  4.] [ 9. 12.]]  D on the left scales the ROWS
print(A2 @ D)                                     # [[ 2.  6.] [ 6. 12.]]  D on the right scales the COLUMNS

P = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
x = np.array([10, 20, 30])
print(P @ x)                                      # [20 30 10] : a cyclic shift
print(np.array_equal(np.linalg.matrix_power(P, 3), np.eye(3, dtype=int)))   # True : three shifts undo themselves

U = np.triu(rng.standard_normal((4, 4)))
V = np.triu(rng.standard_normal((4, 4)))
print(np.allclose(np.tril(U @ V, -1), 0))         # True : product of upper triangular matrices is upper triangular

u, w = np.array([1.0, 2.0]), np.array([3.0, 4.0, 5.0])
R = np.outer(u, w)
print(R)                                          # [[ 3.  4.  5.] [ 6.  8. 10.]]
print(np.linalg.matrix_rank(R))                   # 1 : an outer product has rank one
S = rng.standard_normal((5, 2)) @ rng.standard_normal((2, 5))
print(S.shape, np.linalg.matrix_rank(S))          # (5, 5) 2 : rank(AB) <= min(rank A, rank B)

# %% [markdown]
# Block multiplication gives the same result as ordinary multiplication; appending a column of ones to X is a block operation.

# %%
A = rng.standard_normal((4, 4)); B = rng.standard_normal((4, 4))
A11, A12, A21, A22 = A[:2, :2], A[:2, 2:], A[2:, :2], A[2:, 2:]
B11, B12, B21, B22 = B[:2, :2], B[:2, 2:], B[2:, :2], B[2:, 2:]
C = np.block([[A11 @ B11 + A12 @ B21, A11 @ B12 + A12 @ B22],
              [A21 @ B11 + A22 @ B21, A21 @ B12 + A22 @ B22]])
print(np.allclose(C, A @ B))                      # True

X = np.array([[120.0, 3.0, 10.0], [80.0, 2.0, 25.0], [200.0, 4.0, 5.0]])
Xa = np.hstack([X, np.ones((3, 1))])              # the block matrix [X | 1]
wb = np.array([2.5, 10.0, -1.5, 50.0])            # weights and bias stacked together
print(Xa @ wb)                                    # [365.  232.5 582.5]

# %% [markdown]
# ## Lab 4: Matrices in AI

# %%
# One layer of a network: z = W x + b, then ReLU
W = np.array([[1.0, -1.0], [0.0, 2.0], [3.0, 1.0]])        # 3 x 2
b = np.array([0.0, -4.0, -1.0])
x = np.array([2.0, 1.0])
z = W @ x + b
print(z, np.maximum(0, z))                                  # [ 1. -2.  6.] [1. 0. 6.]

# A batch of 4 examples stored as ROWS: Z = X W^T + b
Xb = np.array([[2.0, 1.0], [0.0, 1.0], [1.0, -1.0], [3.0, 0.0]])
Zb = Xb @ W.T + b
print(Zb.shape, np.allclose(Zb[0], z))                      # (4, 3) True

# %% [markdown]
# Without a nonlinearity, two layers collapse into one matrix.

# %%
W1 = np.array([[1.0, 2.0], [0.0, 1.0]])
W2 = np.array([[2.0, 0.0], [1.0, 1.0]])
print(W2 @ W1)                                              # [[2. 4.] [1. 3.]]
x = np.array([1.0, 1.0])
print(W2 @ (W1 @ x), (W2 @ W1) @ x)                         # [6. 4.] [6. 4.]

x = np.array([1.0, -3.0])
relu = lambda t: np.maximum(0, t)
print(W2 @ relu(W1 @ x), (W2 @ W1) @ x)                     # [0. 0.] [-10.  -8.] : with ReLU they differ

# %% [markdown]
# An embedding lookup is a multiplication by a one-hot vector. A matrix of cosine similarities is a product X X^T.

# %%
E = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9], [1.0, 1.1, 1.2]])
onehot = np.eye(4)[2]                                       # the third word
print(onehot @ E, E[2])                                     # [0.7 0.8 0.9] [0.7 0.8 0.9]

docs = np.array([[3.0, 1.0, 0.0], [6.0, 2.0, 0.0], [0.0, 1.0, 4.0]])
docs_n = docs / np.linalg.norm(docs, axis=1, keepdims=True)  # unit-length rows
print(np.round(docs_n @ docs_n.T, 4))
# [[1.     1.     0.0767]
#  [1.     1.     0.0767]
#  [0.0767 0.0767 1.    ]]

# %% [markdown]
# Powers of an adjacency matrix count walks in a graph; and the cost of a big multiplication.

# %%
Adj = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]])           # path graph 1 - 2 - 3
print(Adj @ Adj)                                            # [[1 0 1] [0 2 0] [1 0 1]] : walks of length 2
print(np.linalg.matrix_power(Adj, 3))                       # [[0 2 0] [2 0 2] [0 2 0]] : walks of length 3

n = 1000
print(f"{n} x {n} product: {2 * n**3:.1e} flops, "
      f"{n * n * 4 / 1e6:.0f} MB per float32 matrix")
# 1000 x 1000 product: 2.0e+09 flops, 4 MB per float32 matrix
