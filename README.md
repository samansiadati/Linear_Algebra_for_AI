# Linear Algebra for AI

Companion code, notebooks, and exercise solutions for the book **_Linear Algebra for AI_** by **Saman Siadati**.

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/code-MIT-green)](LICENSE)

> From vectors to transformers: the linear algebra behind machine learning, explained step by step and backed by runnable Python code.

---

## About the book

*Linear Algebra for AI* builds the subject in four parts: foundations, geometry, spectral methods, and computation in modern AI. Each idea is connected to a task where it is used, such as regression, search, ranking, compression, or attention.

Every chapter follows the same pattern: motivation, definitions, worked examples, **AI applications**, a **code lab**, common mistakes, a summary, and exercises with selected answers.

**Who it is for**
- Students moving from school or first-year mathematics into machine learning.
- Practitioners who use NumPy or deep learning libraries and want to know what happens inside.
- Self-learners who like to test a formula by running it.

This is the second book in the series. The first, *Essential Mathematics for AI*, covers the foundations and has its own [companion repository](https://github.com/samansiadati/Essential-Mathematics-for-AI).

## Chapters

### Part I: Foundations

| # | Chapter | Topics | Labs | Run |
|---|---|---|---|---|
| 1 | [Vectors and Vector Operations](ch01_vectors) | dot product, norms, linear combinations | 4 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/samansiadati/Linear_Algebra_for_AI/blob/main/ch01_vectors/code_lab.ipynb) |
| 2 | [Vector Spaces, Span, and Basis](ch02_vector_spaces) | subspaces, independence, dimension, rank | 4 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/samansiadati/Linear_Algebra_for_AI/blob/main/ch02_vector_spaces/code_lab.ipynb) |
| 3 | [Matrices and Matrix Operations](ch03_matrices) | multiplication, transpose, special and block matrices | 4 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/samansiadati/Linear_Algebra_for_AI/blob/main/ch03_matrices/code_lab.ipynb) |
| 4 | [Systems of Linear Equations](ch04_linear_systems) | Gaussian elimination, null and column space | 4 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/samansiadati/Linear_Algebra_for_AI/blob/main/ch04_linear_systems/code_lab.ipynb) |
| 5 | [Determinants and Inverses](ch05_determinants_inverses) | invertibility, conditioning | 4 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/samansiadati/Linear_Algebra_for_AI/blob/main/ch05_determinants_inverses/code_lab.ipynb) |

### Part II: Geometry of Linear Algebra

| # | Chapter | Topics | Labs | Run |
|---|---|---|---|---|
| 6 | [Norms, Inner Products, and Distances](ch06_norms_distances) | L1/L2/L∞, cosine similarity, metrics | 4 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/samansiadati/Linear_Algebra_for_AI/blob/main/ch06_norms_distances/code_lab.ipynb) |
| 7 | [Orthogonality and Projections](ch07_orthogonality_projections) | Gram–Schmidt, QR, orthogonal matrices | 8 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/samansiadati/Linear_Algebra_for_AI/blob/main/ch07_orthogonality_projections/code_lab.ipynb) |
| 8 | [Linear Transformations](ch08_linear_transformations) | rotation, shear, reflection, change of basis | 6 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/samansiadati/Linear_Algebra_for_AI/blob/main/ch08_linear_transformations/code_lab.ipynb) |
| 9 | [Least Squares and the Pseudoinverse](ch09_least_squares) | regression, ridge, double descent | 7 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/samansiadati/Linear_Algebra_for_AI/blob/main/ch09_least_squares/code_lab.ipynb) |

### Part III: Spectral Methods

| # | Chapter | Topics | Labs | Run |
|---|---|---|---|---|
| 10 | [Eigenvalues and Eigenvectors](ch10_eigenvalues) | power iteration, PageRank, spectral clustering | 6 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/samansiadati/Linear_Algebra_for_AI/blob/main/ch10_eigenvalues/code_lab.ipynb) |
| 11 | [Symmetric and Positive Definite Matrices](ch11_symmetric_positive_definite) | spectral theorem, Cholesky, covariance | 7 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/samansiadati/Linear_Algebra_for_AI/blob/main/ch11_symmetric_positive_definite/code_lab.ipynb) |
| 12 | [Singular Value Decomposition](ch12_svd) | low-rank approximation, image compression | 9 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/samansiadati/Linear_Algebra_for_AI/blob/main/ch12_svd/code_lab.ipynb) |
| 13 | [Principal Component Analysis](ch13_pca) | choosing components, probabilistic and kernel PCA | 9 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/samansiadati/Linear_Algebra_for_AI/blob/main/ch13_pca/code_lab.ipynb) |

### Part IV: Computation and Modern AI

| # | Chapter | Topics | Labs | Run |
|---|---|---|---|---|
| 14 | [Matrix Factorizations and Numerical Linear Algebra](ch14_numerical_linear_algebra) | LU, QR, floating point, sparse matrices | 8 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/samansiadati/Linear_Algebra_for_AI/blob/main/ch14_numerical_linear_algebra/code_lab.ipynb) |
| 15 | [Matrix Calculus](ch15_matrix_calculus) | Jacobians, Hessians, backpropagation | 8 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/samansiadati/Linear_Algebra_for_AI/blob/main/ch15_matrix_calculus/code_lab.ipynb) |
| 16 | [Tensors and Decompositions](ch16_tensors) | broadcasting, einsum, CP, Tucker | 9 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/samansiadati/Linear_Algebra_for_AI/blob/main/ch16_tensors/code_lab.ipynb) |
| 17 | [Linear Algebra Inside Modern Models](ch17_modern_models) | embeddings, attention, LoRA, recommenders | 9 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/samansiadati/Linear_Algebra_for_AI/blob/main/ch17_modern_models/code_lab.ipynb) |

## Quick start

### Option 1: Run in the browser

Click a Colab badge in the tables above. No installation is needed.

The exercise solutions save their plots to files. To see plots inside a notebook, delete the line `matplotlib.use("Agg")` in the first code cell.

### Option 2: Run locally

```bash
git clone https://github.com/samansiadati/Linear_Algebra_for_AI.git
cd Linear_Algebra_for_AI
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook
```

To run a chapter as plain scripts, start from inside its folder, because figures are saved to `figures/` relative to it:

```bash
cd ch01_vectors
python code_lab.py
python exercise_solutions.py
```

## Requirements

Python 3.10 or newer, with:

| Package | Used for |
|---|---|
| `numpy` | all chapters |
| `matplotlib` | figures in the exercise solutions |
| `scipy` | the sparse-matrix lab in Chapter 14 |
| `jupyter` | notebooks |

## Layout

```
.
├── README.md
├── LICENSE
├── requirements.txt
├── build_notebooks.py            turns the .py files into notebooks
├── ch01_vectors/
│   ├── README.md
│   ├── code_lab.py / .ipynb               the Code Lab of the chapter
│   ├── exercise_solutions.py / .ipynb     solutions to the lab exercises (L1, L2, ...)
│   └── figures/                           images produced by the solutions
├── ch02_vector_spaces/
│   └── ...
└── ch17_modern_models/
```

The `.py` files use the `# %%` cell format, so they run as scripts and also work as notebooks in VS Code and Spyder. The `.ipynb` files are generated from them: edit the `.py` file, then run `python build_notebooks.py` from the repository root.

## How to use this material

1. Read the chapter in the book.
2. Predict the output of each lab before you run it.
3. **Change the code**: try other sizes and inputs, and break things to see what happens.
4. Attempt the lab exercises before opening the solutions.

## Good to know

- Timing results depend on your machine. Random experiments use fixed seeds, but results can still differ slightly between library versions.
- Signs of eigenvectors and singular vectors are arbitrary, so your output may differ from the book by a factor of −1.
- Floating-point results are compared with tolerances (`np.allclose`, `np.isclose`), not exact equality.

## Contributing

Found a typo, a wrong answer, or a clearer example? Please open an [issue](https://github.com/samansiadati/Linear_Algebra_for_AI/issues) with the chapter and section, or send a pull request. Keep notebooks runnable from top to bottom.

## How to cite

If you find the book or code useful, you may cite it (appreciated but optional):

```bibtex
@book{siadati_linear_algebra_ai,
  author = {Siadati, Saman},
  title  = {Linear Algebra for {AI}},
  year   = {2026},
  url    = {https://github.com/samansiadati/Linear_Algebra_for_AI}
}
```

## License

The code is released under the MIT License (see [LICENSE](LICENSE)). For the book's text and figures, see the terms in the book.

## Author

**Saman Siadati**, AI researcher.

---

*If this material helps you, consider starring the repository and sharing it.*
