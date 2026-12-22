# Predicting upsets in ATP tennis matches

Semester project for Advanced Data Analytics (HEC Lausanne, autumn 2026).
Author: Matteo Barrella. Proposal approved by the teaching assistant on 1 November 2026.

**Status: complete.** Stages 1 to 5 (data, cleaning and features, models, figures, extra analyses) and the paper are done. Video recording (about 12 minutes): https://www.loom.com/share/e1d0ca1628924dba8cd9502a784e1bb5

## Research question

Beyond the ranking gap, what predicts an upset (the lower-ranked player winning) in an ATP match:
surface, days of inactivity, tournament round and level, recent form, head-to-head and surface
record? Does a non-linear classifier capture interactions that a logistic regression misses?

## Data

ATP tour-level matches 2000-2024 (74,906 rows, 70,564 after cleaning), compiled by Jeff Sackmann.
The original GitHub repository was taken down in September 2026, so the files come from an
archival mirror. Source, commit and licence (CC BY-NC-SA 4.0) are in [`data/SOURCE.md`](data/SOURCE.md).

## Repository layout

```
README.md
paper.pdf                 the paper (SIAM style)
main.py                   runs the five stages below in order (no analysis code of its own)
requirements.txt
code/
  01_get_data.py      checks the data files, downloads missing ones from the pinned mirror commit
  02_clean.ipynb      cleaning, features built from past matches only, leakage checks
  03_models.ipynb     baseline, logistic regression, k-NN, gradient boosting, evaluation
  04_figures.ipynb    figures 1-6 and the results table of the paper, from the saved results
  05_analysis.ipynb   subgroup results, additive vs full boosting, partial dependence (figures 7-9)
  helpers.py          code shared by the notebooks
data/
  atp_matches_YYYY.csv    raw files, 2000-2024
  processed/              table written by 02_clean.ipynb
  SOURCE.md
results/                  tables written by 03_models.ipynb (metrics, CV results, predictions)
figures/                  figures (png and pdf) and results table written by 04_figures.ipynb and 05_analysis.ipynb
```

Video recording (about 12 minutes): https://www.loom.com/share/e1d0ca1628924dba8cd9502a784e1bb5

## How to reproduce

From the repository root:

```
pip install -r requirements.txt
python main.py
```

`main.py` runs the five stages in order, each notebook top to bottom in its own fresh kernel
(started from the folder `code/`, so the relative paths work). It contains no analysis code and does not
modify the notebooks; it only rewrites the files the stages produce (`data/processed`, `results`, `figures`).
It prints a line when each stage starts and ends, and stops at the first error.
A harmless `IPKernelApp WARNING | Kernel is running over TCP without encryption` message appears for each notebook.

The stages can also be run one at a time, which gives the same result:

```
python code/01_get_data.py
cd code
jupyter nbconvert --to notebook --execute --inplace 02_clean.ipynb
jupyter nbconvert --to notebook --execute --inplace 03_models.ipynb
jupyter nbconvert --to notebook --execute --inplace 04_figures.ipynb
jupyter nbconvert --to notebook --execute --inplace 05_analysis.ipynb
```

Running time: about 10 minutes in total. `02_clean.ipynb` under one minute, `03_models.ipynb` about 6 minutes, `04_figures.ipynb` a few seconds, `05_analysis.ipynb` about one minute.
Nothing beyond the course workspace (Nuvolos) is needed.

The three libraries that affect the numbers are pinned in `requirements.txt` to the versions installed on Nuvolos (pandas 2.3.3, NumPy 2.3.5, scikit-learn 1.8.0). With other versions the gradient boosting results move in the third decimal (checked: the AUC of the best model differs by about 0.001), and all saved results match a fresh run on Nuvolos.

Note for Nuvolos: `python main.py` is not affected, but notebooks opened by hand in JupyterLab start their kernels in `/files`, not in the notebook's folder. In that case run
`%cd` into the `code/` folder in a first cell (or start the notebooks from a terminal in
`code/`) so that the relative paths `../data` work.

## No look-ahead

Every player feature (days since last match, win rate over the last 10 matches, record on the
match surface, head-to-head, Elo rating overall and per surface) is computed only from matches that come earlier in a fixed
chronological order (tournament start date, round, match number). Train and test sets are split
by date. `helpers.check_no_lookahead` tests this in two ways: a brute-force recomputation on a
random sample of matches (the Elo ratings are compared with a second, independent implementation),
and a truncation test that rebuilds the features on data cut at a match. Both are run in `02_clean.ipynb`.

## Tools and attribution

* Libraries: pandas, NumPy, scikit-learn, matplotlib, Jupyter (used as intended, no attribution needed).
* Data: Jeff Sackmann, CC BY-NC-SA 4.0 (see above).
* Generative AI: Claude (Anthropic) was used to write the first version of `helpers.py`,
  `01_get_data.py`, `02_clean.ipynb`, `03_models.ipynb`, `04_figures.ipynb`, `05_analysis.ipynb` and `main.py`, to draft this README, to draft the text of the paper from the results, and to search for and check the references of the related-work section. The author reviewed the code.
  This list is the basis for the declaration in the paper's appendix and is kept up to date.
* Elo ratings: the form of the update follows the tennis Elo ratings of FiveThirtyEight (parameters 250, 5 and 0.4 on the 400-point scale, as reported by Hong Suh, "A generalized Elo system for tennis players, part 1", 2020). The implementation in `helpers.py` is original, and the source is named in a comment before the constants.
* Code from the course: none reused.
