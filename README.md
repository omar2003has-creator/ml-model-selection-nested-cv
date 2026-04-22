# Stretch 5B-S1 — Hyperparameter Tuning & Nested Cross-Validation

## How to Run

```bash
python hyperparameter_tuning.py
```

Outputs saved to `results/`:
- `gridsearch_heatmap.png`
- `nested_cv_comparison.csv`

---

## Part 1 — GridSearchCV

### Parameter Grid

| Hyperparameter | Values |
|---|---|
| `n_estimators` | 50, 100, 200 |
| `max_depth` | 3, 5, 10, 20, None |
| `min_samples_split` | 2, 5, 10 |

- **Total fits:** 3 × 5 × 3 × 5 folds = **225 fits**
- **Scoring:** `f1`
- **CV:** 5-fold `StratifiedKFold` (`shuffle=True`, `random_state=42`)
- **Model:** `RandomForestClassifier(class_weight='balanced', random_state=42)`

### Results

| | |
|---|---|
| **Best params** | *(fill after running)* |
| **Best F1** | *(fill after running)* |

### Heatmap

> `results/gridsearch_heatmap.png` — F1 scores across `max_depth × n_estimators` grid, fixed at best `min_samples_split`.

### Analysis

*(Fill in after running — answer these questions in 1 paragraph)*

- Which hyperparameters have the largest impact on F1?
- Is there a clear sweet spot, or does performance plateau?
- Underfitting risk or overfitting risk on this dataset?
- Would you expand the grid? Where and why?

---

## Part 2 — Nested Cross-Validation

### Why Nested CV?

`GridSearchCV.best_score_` is optimistically biased — the same data that selected the hyperparameters also evaluated them. Nested CV fixes this by wrapping the entire tuning procedure in an outer CV loop whose test folds never influenced hyperparameter selection.

### Setup

| | Outer Loop | Inner Loop |
|---|---|---|
| Folds | 5-fold StratifiedKFold | 5-fold StratifiedKFold (GridSearchCV) |
| `random_state` | 99 | 42 |

### Parameter Grids

**Random Forest**

| Hyperparameter | Values |
|---|---|
| `n_estimators` | 50, 100, 200 |
| `max_depth` | 3, 5, 10, 20, None |
| `min_samples_split` | 2, 5, 10 |

**Decision Tree**

| Hyperparameter | Values |
|---|---|
| `max_depth` | 3, 5, 10, 20, None |
| `min_samples_split` | 2, 5, 10 |

Total fits: RF (1,125) + DT (375) = **~1,500 fits**

### Results

| Metric | Random Forest | Decision Tree |
|---|---|---|
| Inner `best_score_` (mean) | *(fill after running)* | *(fill after running)* |
| Outer nested CV score (mean) | *(fill after running)* | *(fill after running)* |
| **Gap (inner − outer)** | *(fill after running)* | *(fill after running)* |

> Full table saved to `results/nest## Stretch 5B-S1 — Hyperparameter Tuning & Nested Cross-Validation

### Part 1 — GridSearchCV

**Dataset:** 3,600 train / 900 test  
**Total fits:** 45 combinations × 5 folds = **225 fits**  
**Scoring:** `f1` | **CV:** 5-fold StratifiedKFold

| | |
|---|---|
| **Best params** | `max_depth=5`, `min_samples_split=10`, `n_estimators=200` |
| **Best F1** | `0.5017` |

![GridSearch Heatmap](results/gridsearch_heatmap.png)

**Analysis**

`max_depth` has the largest impact on F1 — shallow trees (depth 3–5) outperform deeper ones, which suggests the model is more at risk of **overfitting** than underfitting on this dataset. Performance plateaus around `max_depth=5` and does not improve with `max_depth=20` or `None`, meaning additional tree depth adds variance without gaining signal. The best `n_estimators` is 200, though the gap between 100 and 200 is small, indicating diminishing returns. If expanding the grid, I would explore `min_samples_leaf` values (e.g. 5, 10, 20) to add leaf-level regularization, and `max_features` (e.g. `sqrt`, `0.5`) to reduce correlation between trees — both are more impactful than going deeper.

---

### Part 2 — Nested Cross-Validation

**Outer loop:** 5-fold StratifiedKFold (`random_state=99`)  
**Inner loop:** GridSearchCV 5-fold (`random_state=42`)  
**Total fits:** ~1,500

#### Per-Fold Results

**Random Forest**

| Fold | Inner `best_score_` | Outer score |
|------|---------------------|-------------|
| 1 | 0.4904 | 0.4862 |
| 2 | 0.5022 | 0.4791 |
| 3 | 0.5013 | 0.4914 |
| 4 | 0.4994 | 0.5203 |
| 5 | 0.4918 | 0.4885 |

**Decision Tree**

| Fold | Inner `best_score_` | Outer score |
|------|---------------------|-------------|
| 1 | 0.4798 | 0.4809 |
| 2 | 0.4774 | 0.4598 |
| 3 | 0.4740 | 0.4608 |
| 4 | 0.4726 | 0.4946 |
| 5 | 0.4799 | 0.4745 |

#### Comparison Table

| Metric | Random Forest | Decision Tree |
|---|---|---|
| Inner `best_score_` (mean) | 0.4970 | 0.4768 |
| Outer nested CV score (mean) | 0.4931 | 0.4741 |
| **Gap (inner − outer)** | **0.0039** | **0.0026** |

**Analysis**

Surprisingly, the Random Forest shows a slightly **larger** gap (0.0039) than the Decision Tree (0.0026), though both gaps are small. This is somewhat counterintuitive — decision trees have higher variance and are typically more sensitive to which samples appear in each fold, so we would expect DT to have the larger gap. The likely explanation here is that the RF grid is larger (45 combinations vs 15), giving GridSearchCV more opportunities to overfit the inner CV folds through selection bias. With more candidates evaluated, the chance of picking a lucky combination increases even when the true differences are small.

Both gaps are very small overall, which reflects the dataset size (~3,600 training rows). Selection bias shrinks with more data because each fold is large enough that the best hyperparameters on one fold generalize well to another. On a much smaller dataset (e.g. 300 rows), these gaps would be substantially larger.

The `GridSearchCV.best_score_` from Part 1 (`0.5017`) is reasonably trustworthy for the Random Forest — the nested CV outer mean of `0.4931` is only 0.0086 lower, confirming minimal optimistic bias. The same holds for the Decision Tree. In both cases, the honest nested CV estimate is close enough to the inner score that the Part 1 result can be used for model selection with confidence on this dataset.

This mirrors the held-out test set principle from Week A: any data that informed a decision — whether that decision is "which threshold to use," "which features to keep," or "which hyperparameters to pick" — cannot also honestly evaluate that decision. Nested CV enforces this by ensuring the outer test folds are never touched during inner hyperparameter selection, giving a truly unbiased performance estimate.ed_cv_comparison.csv`

### Analysis

*(Fill in after running — answer these questions in 1-2 paragraphs)*

- Which model family shows a larger gap? Why does this make sense given RF vs DT variance?
- Is `GridSearchCV.best_score_` from Part 1 trustworthy for RF? For DT? Cite the gap values.
- How is nested CV the hyperparameter-tuning equivalent of a held-out test set?