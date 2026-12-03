# Breast cancer morphology classification

An educational, AI-assisted computational biology project comparing classifiers on the Wisconsin Diagnostic Breast Cancer dataset. The goal is to learn reproducible evaluation, not to develop a clinical diagnostic tool.

## Data
569 samples, 30 numerical features; 212 malignant and 357 benign. Features describe cell nuclei in digitized fine needle aspirate images. Source: [UCI dataset](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic), loaded through scikit-learn.

## Methods
A stratified 80/20 train/test split with seed 42. Five-fold stratified cross-validation on training data compares a dummy baseline, scaled logistic regression and random forest. Scaling occurs inside the pipeline to prevent leakage. Malignancy is the positive class. No hyperparameter tuning is performed.

## Reproduce
```sh
python -m pip install -r requirements.txt
python analysis.py
```

## Changing settings
Edit the settings at the top of `analysis.py` to change the test fraction, random seed, cross-validation folds or number of random forest trees. The reported results use the default settings.

## Results
See [metrics](results/metrics.csv) for cross-validation ROC-AUC and held-out accuracy, sensitivity, specificity and ROC-AUC.

![ROC curves](results/roc.png)

## Limitations
Small historical dataset, no external validation, no prospective evaluation or subgroup analysis. Test results are descriptive and not evidence of clinical utility. AI assistance was used to develop the code and documentation; this is a learning project.
