from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score, recall_score, roc_auc_score,
    RocCurveDisplay, ConfusionMatrixDisplay,
)

# Settings
seed = 42
test_size = 0.2
folds = 5
n_trees = 200
results = Path(__file__).resolve().parent / 'results'
results.mkdir(exist_ok=True)

# Prepare data (malignant = 1, benign = 0)
X, y = load_breast_cancer(return_X_y=True, as_frame=True)
y = 1 - y
assert not X.isna().any().any(), 'Missing feature values'
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size, stratify=y, random_state=seed
)

# Scale logistic regression within each training fold to avoid leakage.
models = {
    'Baseline': DummyClassifier(strategy='prior'),
    'Logistic regression': make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=3000)
    ),
    'Random forest': RandomForestClassifier(n_estimators=n_trees, random_state=seed),
}
cv = StratifiedKFold(folds, shuffle=True, random_state=seed)

# Train and compare models
metrics = []
fig, ax = plt.subplots()
for name, model in models.items():
    auc = cross_val_score(model, X_train, y_train, cv=cv, scoring='roc_auc')
    model.fit(X_train, y_train)
    predicted = model.predict(X_test)
    probability = model.predict_proba(X_test)[:, 1]

    metrics.append({
        'model': name,
        'cv_auc_mean': auc.mean(),
        'cv_auc_sd': auc.std(),
        'test_accuracy': accuracy_score(y_test, predicted),
        'test_sensitivity': recall_score(y_test, predicted),
        'test_specificity': recall_score(y_test, predicted, pos_label=0),
        'test_auc': roc_auc_score(y_test, probability),
    })
    RocCurveDisplay.from_predictions(y_test, probability, name=name, ax=ax)

    if name != 'Baseline':
        matrix = ConfusionMatrixDisplay.from_predictions(
            y_test, predicted, display_labels=['Benign', 'Malignant']
        )
        filename = name.replace(' ', '_') + '_confusion.png'
        matrix.figure_.tight_layout()
        matrix.figure_.savefig(results / filename, dpi=150)
        plt.close(matrix.figure_)

# Save plots and results
ax.plot([0, 1], [0, 1], '--', color='gray')
fig.tight_layout()
fig.savefig(results / 'roc.png', dpi=150)
plt.close(fig)

summary = pd.DataFrame(metrics)
summary.to_csv(results / 'metrics.csv', index=False)
print(summary.round(3).to_string(index=False))
