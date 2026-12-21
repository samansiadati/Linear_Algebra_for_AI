"""Convert the percent-format scripts (# %%) in every chapter folder (ch01_*, ch02_*, ...) to .ipynb files.
Usage: python build_notebooks.py   (run from the repository root)
"""
import json, pathlib

def convert(py_path):
    cells, kind, buf = [], None, []
    def flush():
        if kind is None:
            return
        text = "\n".join(buf).strip("\n")
        if not text:
            return
        if kind == "markdown":
            text = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in text.split("\n"))
            cells.append({"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)})
        else:
            cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                          "outputs": [], "source": text.splitlines(True)})
    for line in py_path.read_text().splitlines():
        if line.startswith("# %%"):
            flush(); buf = []
            kind = "markdown" if "[markdown]" in line else "code"
        else:
            buf.append(line)
    flush()
    nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}}}
    out = py_path.with_suffix(".ipynb")
    out.write_text(json.dumps(nb, indent=1))
    print("wrote", out)

for p in sorted(pathlib.Path(".").glob("ch[0-9][0-9]_*/*.py")):
    convert(p)
