# Water Potability - Machine Learning
### [Author: Lucas Barbosa Nascimento](https://github.com/Lucasbnas435)

Binary classification that predicts whether a water sample is potable (1) or not (0) from nine water quality measurements. The project covers exploratory analysis, leakage-free modelling, evaluation with uncertainty estimates, and a command-line tool for new predictions.

> **Educational use only.** There are strong signs that the data are synthetic, and the models misclassify about one third of the samples. Do not use them to decide whether water is safe to drink.

## Key findings

1. **The signal lies in spread and interactions, not in means.** Both classes have nearly identical averages, so linear correlation with the target is close to zero and plain logistic regression performs at chance level in cross-validation.
2. **Non-linear models reach a similar level.** Very different algorithms score between 0.68 and 0.71 of cross-validated ROC AUC, which suggests a limit set by the data rather than by the algorithm.
3. **The selected model is an ensemble** with 68.0% accuracy in cross-validation and 67.1% on the test set, against 61.0% for always answering "not potable".

## Results

| Model | AUC (CV) | Accuracy (CV) | AUC (test) | Accuracy (test) | Test accuracy 95% CI |
|---|---|---|---|---|---|
| **Ensemble (selected)** | **0.706** | **0.680** | 0.666 | 0.671 | 0.636–0.706 |
| ExtraTrees | 0.699 | 0.664 | 0.672 | 0.649 | 0.613–0.686 |
| SVM (RBF) | 0.698 | 0.655 | 0.645 | 0.614 | 0.578–0.649 |
| RandomForest | 0.693 | 0.677 | 0.663 | 0.672 | 0.637–0.707 |
| Quadratic logistic | 0.684 | 0.666 | 0.668 | 0.657 | 0.622–0.692 |
| QDA | 0.683 | 0.670 | 0.668 | 0.657 | 0.622–0.694 |
| XGBoost | 0.676 | 0.663 | 0.636 | 0.645 | 0.610–0.678 |
| Majority class | 0.500 | 0.610 | 0.500 | 0.610 | 0.575–0.646 |
| Logistic regression | 0.481 | 0.610 | 0.548 | 0.610 | 0.575–0.646 |

CV = repeated cross-validation on the training set. The ensemble was selected by cross-validated AUC, before looking at the test set. Its advantage is small and the test set does not confirm it: the intervals of the non-linear models overlap.

![Cross-validated model comparison](reports/figures/cv_model_comparison.png)

![ROC curve and confusion matrix on the test set](reports/figures/test_evaluation.png)

## What the data show

![Distributions by class](reports/figures/eda_distributions.png)

The classes share the same centre but have different widths, mainly in `Sulfate`, `Hardness`, `ph` and `Chloramines`. Some correlations also switch sign between classes: `ph × Sulfate` goes from +0.24 (not potable) to −0.22 (potable).

![Difference in correlation between classes](reports/figures/eda_interactions.png)

## Dataset

Source: [Water Quality and Potability (Kaggle)](https://www.kaggle.com/datasets/uom190346a/water-quality-and-potability), with 3,276 samples, 61% of them not potable.

| Column | Description | Unit | Missing |
|---|---|---|---|
| ph | pH level | 0–14 | 491 (15.0%) |
| Hardness | Hardness, a measure of mineral content | mg/L | 0 |
| Solids | Total dissolved solids | mg/L | 0 |
| Chloramines | Chloramines concentration | mg/L | 0 |
| Sulfate | Sulfate concentration | mg/L | 781 (23.8%) |
| Conductivity | Electrical conductivity | µS/cm | 0 |
| Organic_carbon | Organic carbon content | mg/L | 0 |
| Trihalomethanes | Trihalomethanes concentration | µg/L | 162 (4.9%) |
| Turbidity | Turbidity, a measure of clarity | NTU | 0 |
| Potability | Target: 1 potable, 0 not potable | - | 0 |

The Kaggle page does not state the units; the ones above are those conventionally used for these measurements and are assumed throughout the project.

## Getting started

Requires Python 3.12 or later (tested with 3.13 on Windows). From the repository root:

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
```

The trained models and results are versioned, so predictions and notebooks work right after installation.

### Predicting new samples

The CSV must contain the nine input columns; missing values are accepted.

```bash
python -m water_potability.predict samples.csv --model BestModel --threshold balanced
```

`--model` accepts `BestModel` (ensemble, default), `RandomForestModel` or `XGBoostModel`. `--threshold` sets how much evidence is needed to answer "potable":

| Option | When to use it |
|---|---|
| `default` | General use: the usual cut-off of 0.5 |
| `balanced` | Finding more potable samples matters, accepting more false positives |
| `high_precision` | Approving a non-potable sample is the worst error |

The output has the model score and the predicted class for each sample. The `.joblib` files require the scikit-learn and XGBoost versions pinned in `pyproject.toml` and should only be loaded from trusted sources.

### Notebooks

```bash
jupyter lab notebooks
```

1. `01_exploratory_analysis.ipynb`: data quality, missing values and class differences.
2. `02_model_evaluation.ipynb`: model comparison, learning curve, variable importance, test evaluation and thresholds.

### Reproducing the results

```bash
python -m water_potability.tune   # hyperparameter search
python -m water_potability.train  # comparison, final test and saved models
pytest                            # tests
```

On an 8-core laptop, the search and the training take about 5 minutes each. `tune` accepts `--models` to tune only some of the models. Run the notebooks again afterwards to update the figures.

## Project structure

```
.
├── data/raw/water_potability.csv        # dataset, never modified
├── docs/methodology.md                  # decisions, metrics and limitations
├── models/                              # trained models (.joblib)
├── notebooks/
│   ├── 01_exploratory_analysis.ipynb
│   └── 02_model_evaluation.ipynb
├── reports/
│   ├── figures/                         # charts generated by the notebooks
│   └── results/                         # metrics, scores and hyperparameters
├── src/water_potability/
│   ├── data.py                          # paths, loading and splitting
│   ├── models.py                        # pipelines and search spaces
│   ├── evaluation.py                    # metrics, thresholds and intervals
│   ├── plots.py                         # chart style
│   ├── tune.py                          # hyperparameter search
│   ├── train.py                         # comparison and final evaluation
│   └── predict.py                       # command-line predictions
├── tests/test_pipeline.py
├── .github/workflows/tests.yml          # runs the tests on push and pull request
├── pyproject.toml                       # package and dependencies
└── LICENSE
```

See [methodology.md](docs/methodology.md) for the methodological details.

## License

The code is released under the [MIT License](LICENSE). The dataset is distributed on Kaggle under the Apache 2.0 license.

## Contact

- GitHub: https://github.com/Lucasbnas435
- LinkedIn: https://linkedin.com/in/lucasbnas
- Kaggle: https://www.kaggle.com/lucasbnas
