"""Run the whole project, stage by stage.

    python main.py

This file holds no analysis. It only runs the stages in order, each in its own
fresh kernel, the same as running them by hand:

    code/01_get_data.py     check the data files (download the missing ones)
    code/02_clean.ipynb     cleaning, features, leakage checks
    code/03_models.ipynb    models and evaluation
    code/04_figures.ipynb   figures 1-6 and the results table
    code/05_analysis.ipynb  extra analyses, figures 7-9

The notebooks are executed in memory and are not modified: the files they write
(data/processed, results, figures) are the only things that change.
Total running time: about 10 minutes.
"""
import subprocess
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

CODE = Path(__file__).resolve().parent / "code"
NOTEBOOKS = [
    "02_clean.ipynb",
    "03_models.ipynb",
    "04_figures.ipynb",
    "05_analysis.ipynb",
]


def run_script(name: str) -> None:
    subprocess.run([sys.executable, str(CODE / name)], cwd=CODE, check=True)


def run_notebook(name: str) -> None:
    # The notebooks use paths such as ../data, so they run from the folder code/.
    nb = nbformat.read(CODE / name, as_version=4)
    client = NotebookClient(
        nb,
        kernel_name="python3",
        timeout=None,
        resources={"metadata": {"path": str(CODE)}},
    )
    client.execute()


def main() -> None:
    start = time.time()
    steps = [("01_get_data.py", run_script)] + [(n, run_notebook) for n in NOTEBOOKS]
    for name, run in steps:
        t0 = time.time()
        print(f"[{name}] running ...", flush=True)
        try:
            run(name)
        except Exception:
            print(f"[{name}] failed", flush=True)
            raise
        print(f"[{name}] done in {time.time() - t0:.0f} s", flush=True)
    print(f"All stages done in {(time.time() - start) / 60:.1f} minutes.")


if __name__ == "__main__":
    main()
