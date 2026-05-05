# Machine Learning Exercises

A collection of classroom machine learning exercises for the Baylor University AI course, built with [scikit-learn](https://scikit-learn.org/). Each script is a standalone, self-contained example covering classification or regression on a well-known dataset.

## Contents

| File | Dataset | Technique | Goal |
|------|---------|-----------|------|
| [ml1.py](ml1.py) | `load_digits` (8×8 handwritten digits) | KNN classification | Recognize digits 0–9; visualize errors with a confusion-matrix heatmap |
| [iris.py](iris.py) | `load_iris` | KNN classification | Predict Iris species (setosa / versicolor / virginica) and inspect mistakes |
| [iris_claude.py](iris_claude.py) | `load_iris` | KNN classification | Cleaner alternative implementation of the iris exercise |
| [ml2.py](ml2.py) | `fetch_california_housing` | Linear regression | Predict median house value from 8 numeric features; plot expected vs. predicted |
| [ml3.py](ml3.py) | `scikit-learn/auto-mpg` (HuggingFace) | Linear regression | Predict fuel economy (MPG) — first using weight only, then a multi-feature model |
| [diabetes.py](diabetes.py) | `load_diabetes` | Linear regression | Exercise stub: explore the dataset and fit a regression with a scatterplot + regression line |
| [zipping.py](zipping.py) | — | Python basics | Quick demo of `zip()` over multiple lists |

## What each exercise demonstrates

### Classification
- **[ml1.py](ml1.py) — Digits**: train/test split → `KNeighborsClassifier` → score → confusion matrix as a seaborn heatmap.
- **[iris.py](iris.py) / [iris_claude.py](iris_claude.py) — Iris**: the same pipeline applied to the classic iris dataset, mapping numeric labels back to species names and listing every wrong prediction.

### Regression
- **[ml2.py](ml2.py) — California Housing**: pandas EDA (describe + per-feature scatterplots) → `LinearRegression` → coefficients per feature → expected-vs-predicted scatter with a y = x reference line.
- **[ml3.py](ml3.py) — Auto MPG**: simple regression of weight against MPG (saved to `weight_vs_mpg.png`), then a multi-feature model using cylinders, displacement, horsepower, weight, acceleration, and model year.

## Setup

Requires Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`ml3.py` additionally needs the HuggingFace `datasets` package:

```bash
pip install datasets
```

## Running

Each script is independent — run whichever exercise you want:

```bash
python ml1.py
python iris.py
python ml2.py
python ml3.py
```

Most scripts open a matplotlib window with the final plot. Close it to let the script exit.

## Notes

- Generated figures (`*.png`) are git-ignored — they are produced by the scripts and should not be committed.
- The `.venv/` directory is also ignored; recreate it locally with the steps above.
