# Linear Algebra for AI: companion code

Code, notebooks, and exercise solutions for the book **Linear Algebra for AI** by Saman Siadati.
Every code lab in the book runs here, and you are encouraged to change it and experiment.

Companion repository of the first book: https://github.com/samansiadati/Essential-Mathematics-for-AI

## Setup

```bash
git clone https://github.com/samansiadati/Linear_Algebra_for_AI.git
cd Linear_Algebra_for_AI
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook
```

Python 3.10 or newer is required.

## Chapters

| Folder | Chapter |
|--------|---------|
| [`ch01_vectors`](ch01_vectors) | 1. Vectors and Vector Operations |

More chapters will be added as the book grows.

## Layout of a chapter folder

```
ch01_vectors/
  code_lab.py / code_lab.ipynb                  the Code Lab printed in the book (Labs 1-4)
  exercise_solutions.py / .ipynb                solutions to the lab exercises (L1-L6)
  figures/                                      images produced by the solutions
```

Every chapter folder uses the same file names.

- The `.py` files use the `# %%` cell format, so they run as plain scripts and also open as notebooks in VS Code and Spyder.
- The `.ipynb` files are generated from them: edit the `.py` file, then run `python build_notebooks.py` from the repository root.
- Run scripts from inside their chapter folder (`cd ch01_vectors && python code_lab.py`), because figures are saved to `figures/` relative to it. Jupyter does this automatically.

## Notes

- Outputs of the timing experiments and of the random experiments depend on your machine and seed.
- Floating-point results are compared with tolerances (`np.allclose`, `np.isclose`), never with `==`.

## License and citation

You are free to copy, share, and use this material. If you find it useful, please cite the book (optional).
