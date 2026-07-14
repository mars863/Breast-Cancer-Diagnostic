# Technical Documentation — Breast Cancer Classification

## 1. Overview

This project builds a supervised binary classifier that predicts whether a breast tumor is **malignant (M)** or **benign (B)** from 30 numeric features derived from digitized images of fine needle aspirate (FNA) of breast masses. Seven algorithms are trained on the same preprocessed data and compared on standard classification metrics; the best model is persisted with `joblib` for downstream inference.

## 2. Dataset

| Property | Value |
|---|---|
| File | `data.csv` |
| Rows | 569 |
| Raw columns | 33 (`id`, `diagnosis`, 30 features, `Unnamed: 32`) |
| Final feature count | 30 |
| Target | `diagnosis` (`M` / `B`) |
| Missing values | None (after dropping `Unnamed: 32`, which is entirely empty) |
| Duplicate rows | None |

### Feature groups

Each of the following 10 measurements is provided as a **mean**, **standard error (`_se`)**, and **"worst"** (largest/most severe) value, giving 30 total features:

- `radius`, `texture`, `perimeter`, `area`, `smoothness`
- `compactness`, `concavity`, `concave points`, `symmetry`, `fractal_dimension`

## 3. Preprocessing Steps

1. **Load data:** `pd.read_csv("data.csv")`
2. **Drop `Unnamed: 32`:** an empty column introduced by a trailing comma in the source CSV
3. **Null/duplicate check:** confirmed clean, no imputation needed
4. **Drop `id`:** not predictive, purely an identifier
5. **Exploratory analysis:**
   - Class balance via `sns.barplot` / `sns.histplot` on `diagnosis`
   - Per-feature boxplots to visually inspect outliers (no clipping/removal was ultimately applied — an IQR-based clipping step was drafted in the notebook but not executed)
   - Per-feature histograms to inspect distributions
6. **Label encoding:** `diagnosis` mapped from `{B, M}` to `{0, 1}` via `sklearn.preprocessing.LabelEncoder` (`B → 0`, `M → 1`)
7. **Train/test split:** `train_test_split(X, y, test_size=0.20, random_state=42)` → 455 training rows, 114 test rows
8. **Feature scaling:** `StandardScaler` applied to `X_train` and `X_test`

   ⚠️ **Known issue:** in the current notebook, the test set is scaled with a **separate** `StandardScaler` instance fit on the test data (`se.fit_transform(X_test_scaled)`), rather than reusing the scaler fit on the training data (`s.transform(X_test)`). This means train and test features are not on a strictly identical scale, which can distort evaluation metrics and will definitely cause problems at real inference time, since a production input needs to be transformed with the *training* scaler. See §7 for the recommended fix.

## 4. Models Trained

All 7 models are trained on `X_train_scaled` / `y_train` and evaluated on `X_test_scaled` / `y_test`:

| Model | Library |
|---|---|
| Logistic Regression | `sklearn.linear_model.LogisticRegression` |
| Random Forest | `sklearn.ensemble.RandomForestClassifier` |
| XGBoost | `xgboost.XGBClassifier` |
| Gradient Boosting | `sklearn.ensemble.GradientBoostingClassifier` |
| SVC | `sklearn.svm.SVC` |
| KNN | `sklearn.neighbors.KNeighborsClassifier` |
| Decision Tree | `sklearn.tree.DecisionTreeClassifier` |

An additional hyperparameter search was run separately on a **Random Forest** using `RandomizedSearchCV` (5-fold CV, 10 iterations) over:

```python
param_dist = {
    "n_estimators": [100, 200, 300],
    "max_depth": [5, 10, 15, None],
    "min_samples_split": [2, 5, 10]
}
```

This tuned Random Forest reached **0.9649** accuracy on the test set (same as the untuned Random Forest / Gradient Boosting in the main comparison), so it did not outperform Logistic Regression and was not the model exported.

An untuned XGBoost run earlier in the notebook (before the 7-model comparison) reached **0.9561** accuracy, consistent with its result in the full comparison table.

## 5. Results

### 5.1 Accuracy comparison (all 7 models)

| Model | Accuracy |
|---|---|
| Logistic Regression | 0.9825 |
| SVC | 0.9737 |
| Random Forest | 0.9649 |
| Gradient Boosting | 0.9649 |
| XGBoost | 0.9561 |
| KNN | 0.9561 |
| Decision Tree | 0.9298 |

### 5.2 Full metrics per model

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.9825 | 1.0000 | 0.9535 | 0.9762 | 0.9767 |
| Random Forest | 0.9649 | 0.9756 | 0.9302 | 0.9524 | 0.9581 |
| XGBoost | 0.9561 | 0.9750 | 0.9070 | 0.9398 | 0.9464 |
| Gradient Boosting | 0.9649 | 0.9756 | 0.9302 | 0.9524 | 0.9581 |
| SVC | 0.9737 | 0.9762 | 0.9535 | 0.9647 | 0.9697 |
| KNN | 0.9561 | 0.9524 | 0.9302 | 0.9412 | 0.9510 |
| Decision Tree | 0.9298 | 0.9268 | 0.8837 | 0.9048 | 0.9207 |

### 5.3 Confusion matrix — Logistic Regression (selected model)

```
              Predicted Benign   Predicted Malignant
Actual Benign         71                  0
Actual Malignant       2                 41
```

- **0 false positives** (no benign case misclassified as malignant → precision 1.0)
- **2 false negatives** (2 malignant cases misclassified as benign) — this is the main error mode to be aware of, since missed malignant cases are the costlier error in a screening context

## 6. Model Export

The Logistic Regression model was serialized with:

```python
import joblib
joblib.dump(trained_models["Logistic Regression"], "logistic_regression_model.pkl")
```

**To load and use it:**

```python
import joblib
model = joblib.load("logistic_regression_model.pkl")
predictions = model.predict(X_new_scaled)   # X_new_scaled must be scaled the same way as training data
probabilities = model.predict_proba(X_new_scaled)
```

Note: the pickled model was created with an older scikit-learn version; loading it in a newer environment may trigger an `InconsistentVersionWarning` from scikit-learn. This is a compatibility warning, not necessarily an error — but re-training and re-saving with the currently installed scikit-learn version is recommended before deploying it anywhere long-lived.

## 7. Recommended Fixes for Production Use

If this notebook is adapted into a reusable pipeline (e.g. for the internship deliverable), consider:

1. **Fix the scaler leakage:** fit `StandardScaler` once on `X_train`, then use `.transform()` (not `.fit_transform()`) on `X_test` and on any new inference data. Persist the fitted scaler alongside the model (`joblib.dump(scaler, "scaler.pkl")`) so inference-time inputs can be scaled consistently.
2. **Persist the `LabelEncoder`** used for `diagnosis` if predictions need to be mapped back to `M`/`B` labels.
3. **Add cross-validation** to the final model comparison (currently a single 80/20 split) for a more robust accuracy estimate.
4. **Complete the outlier-handling cell:** the IQR-based clipping logic is present but not applied (`df[col].clip` is referenced without bounds arguments or reassignment).
5. **Pin dependency versions** (especially `scikit-learn` and `xgboost`) in a `requirements.txt` to avoid the version-mismatch warning on model load.

## 8. Reproducing the Results

```bash
pip install numpy pandas seaborn matplotlib scikit-learn xgboost joblib
jupyter notebook Breast_Cancer.ipynb
# Run all cells top to bottom
```

Random seeds used: `random_state=42` for the train/test split, XGBoost, Gradient Boosting, and Decision Tree; `random_state=40` for Logistic Regression; `random_state=50` for Random Forest. SVC and KNN do not use a random seed.
