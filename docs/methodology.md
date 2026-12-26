# Methodology

This document explains the decisions behind the project. Results are in the [README](../README.md) and the analyses in the [notebooks](../notebooks).

## 1. Workflow

```
CSV ──> stratified 80/20 split (seed 42)
          │
          ├─ training (2,620) ─> EDA with target ─> hyperparameter search ─> comparison ─> thresholds
          │                                                                       │
          └─ test (656) ──────────────────────────────────────> final evaluation <┘
```

The test set is only scored at the end of `python -m water_potability.train`. The search, model selection and thresholds use the training set alone. General descriptive statistics (size, missing values, skewness) and an initial check of class differences covered the full dataset.

## 2. Preventing data leakage

| Risk | Safeguard |
|---|---|
| Statistics computed with test data | Imputation and scaling inside the `Pipeline` |
| Leakage between folds | The whole pipeline is refitted in each fold |
| Hyperparameters chosen on the test set | `tune` uses only the training set |
| Threshold chosen on the test set | Set with out-of-fold training predictions |
| SVM calibrated on data it has seen | Cross-validation inside the training data |
| Model chosen by test results | Criterion fixed beforehand: highest mean cross-validated AUC |

Automated tests check that the split is disjoint and reproducible, that the imputer learns only from training data, that the prediction for a row does not depend on other rows, and that shuffled labels bring the AUC to about 0.5.

## 3. Models

| Model | Why it is included |
|---|---|
| Majority class | Lower bound for comparison |
| Logistic regression | Checks for linear signal (none that is useful) |
| QDA and quadratic logistic | Model variances and interactions, the signal found in the EDA |
| SVM (RBF) | Smooth non-linear boundary |
| RandomForest | Averages decorrelated trees; robust and captures interactions |
| ExtraTrees | A more randomized forest with lower variance |
| XGBoost | Gradient boosting, a strong reference for tabular data |
| Ensemble | Average probability of the five tuned models |

### Hyperparameter search

Random search with 25 combinations per model, 5 stratified folds and ROC AUC as the objective. Forests use 100 trees during the search and 300 in the final model. The search spaces are in `src/water_potability/models.py` and the selected values in `reports/results/tuning/`.

Ensemble members were tuned on the same training set used for the comparison. Using different folds reduces, but does not eliminate, the optimism of that step.

## 4. Metrics

- **ROC AUC** (selection criterion): probability that a potable sample scores higher than a non-potable one. It does not depend on the threshold.
- **Accuracy:** only meaningful against the 61% of the majority class.
- **Balanced accuracy:** mean of the hit rate in each class; 0.5 equals chance.
- **Macro F1:** mean F1 of the two classes.
- **Precision and recall for the potable class:** precision matters most for safety, because it measures how many samples declared potable really are.

### Uncertainty

- Model comparison: paired differences per fold, with the Nadeau-Bengio correction.
- Test set: 95% intervals from 1,000 bootstrap resamples. They do not include the variation from retraining the model.

## 5. Decision thresholds

| Threshold | Definition | Ensemble on the test set |
|---|---|---|
| `default` | 0.5 | precision 0.65; recall 0.34 |
| `balanced` | maximizes balanced accuracy | precision 0.53; recall 0.49 |
| `high_precision` | targets 70% precision | precision 0.69; recall 0.29 |

## 6. Performance ceiling

- Very different models (QDA, SVM, forests, boosting) reach a similar level.
- The learning curve of the SVM nearly levels off: validation AUC rises from 0.614 with 314 samples to 0.700 with 1,799 and 0.702 with 2,096. More samples like these would probably help little.
- Changing the imputation strategy of the SVM brought no clear gain: 0.702 with the median, 0.703 with iterative imputation and 0.698 with KNN.

![Learning curve](../reports/figures/learning_curve_svm.png)

This is evidence, not proof, of a ceiling near 0.70 AUC. Variables such as microbiological contamination, heavy metals, source and collection date would probably be more useful than new algorithms.

## 7. Variable importance

Importance is measured as the drop in ROC AUC when a variable is shuffled, on training samples the SVM did not see. `ph` (0.109) and `Sulfate` (0.104) lead, followed by `Hardness`, `Chloramines` and `Solids` (0.05 each). `Turbidity` and `Organic_carbon` contribute little (0.01 each). This describes the model, not a causal relationship.

![Permutation importance](../reports/figures/permutation_importance.png)

## 8. Limitations

1. **Data origin.** Median dissolved solids are about 21,000 mg/L (palatability reference: up to 1,000), the correlation between solids and conductivity is 0.01, and almost all distributions are symmetric. This pattern is typical of synthetic data, although the source does not confirm it.
2. **Undocumented label.** How potability was determined is unknown.
3. **Generalization.** There is no validation with data from another source.
4. **Small test set.** With 656 samples, accuracy has a margin of about ±3.5 points.

The WHO and EPA references used in the EDA are approximate and mix health limits with aesthetic or operational values.
