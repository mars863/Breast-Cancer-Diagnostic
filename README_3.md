# Details
intern ID =	CITS4273
Full Name =	Arshad Alom
No. of Weeks =	6 Weeks
Project Name = Boston Housing Price Prediction Using XGBoost



# Breast Cancer Classification

Machine learning project that classifies breast tumors as **malignant** or **benign** using the Wisconsin Breast Cancer diagnostic dataset. Seven classification algorithms are trained and compared, with the best-performing model (Logistic Regression) exported for reuse.

## Project Structure

```
.
├── Breast_Cancer.ipynb           # Main notebook: EDA, preprocessing, training, evaluation
├── data.csv                      # Wisconsin Breast Cancer diagnostic dataset (569 samples)
├── logistic_regression_model.pkl # Trained Logistic Regression model (best performer)
├── README.md
└── DOCUMENTATION.md              # Detailed technical documentation
```

## Dataset

- **Source:** Wisconsin Breast Cancer Diagnostic dataset
- **Samples:** 569
- **Features:** 30 numeric features computed from digitized images of breast mass cell nuclei (radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension — each as mean, standard error, and "worst" value)
- **Target:** `diagnosis` — `M` (malignant) or `B` (benign), label-encoded to `1` / `0`
- **Dropped columns:** `id`, `Unnamed: 32` (empty column)

## Pipeline

1. Load and clean data (drop `id`, empty `Unnamed: 32` column; check nulls/duplicates)
2. Exploratory data analysis (class balance, distributions, boxplots for outliers)
3. Label-encode the `diagnosis` target
4. Train/test split (80/20, `random_state=42`)
5. Feature scaling with `StandardScaler`
6. Train and compare 7 classifiers
7. Evaluate on accuracy, precision, recall, F1, ROC AUC, and confusion matrix
8. Export the best model with `joblib`

## Model Comparison

| Model | Accuracy |
|---|---|
| **Logistic Regression** | **0.9825** |
| SVC | 0.9737 |
| Random Forest | 0.9649 |
| Gradient Boosting | 0.9649 |
| XGBoost | 0.9561 |
| KNN | 0.9561 |
| Decision Tree | 0.9298 |

Logistic Regression gave the best result and was saved to `logistic_regression_model.pkl`.

**Best model — Logistic Regression detailed metrics:**

| Metric | Score |
|---|---|
| Accuracy | 0.9825 |
| Precision | 1.0000 |
| Recall | 0.9535 |
| F1 Score | 0.9762 |
| ROC AUC | 0.9767 |

## Requirements

```
numpy
pandas
seaborn
matplotlib
scikit-learn
xgboost
joblib
```

Install with:

```bash
pip install numpy pandas seaborn matplotlib scikit-learn xgboost joblib
```

## Usage

### Run the notebook

```bash
jupyter notebook Breast_Cancer.ipynb
```

### Load the saved model for inference

```python
import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler

model = joblib.load("logistic_regression_model.pkl")

# X_new must have the same 30 features, in the same order, as training data,
# and must be scaled the same way (fit a StandardScaler on the training set
# and reuse it — see DOCUMENTATION.md for details).
predictions = model.predict(X_new_scaled)
```

## Notes / Known Limitations

- The test set is scaled with a `StandardScaler` fit independently on the test set rather than reusing the scaler fit on the training set. This is a data-leakage-adjacent inconsistency worth fixing before production use — see `DOCUMENTATION.md` for the recommended fix.
- The saved `.pkl` model was trained with an older version of scikit-learn; loading it with a newer version may raise an `InconsistentVersionWarning`.

See `DOCUMENTATION.md` for full technical details, methodology, and reproduction steps.
