# src/evaluate.py
from sklearn.model_selection import cross_val_score, StratifiedKFold
import numpy as np

def cross_validate_model(model, X, y, cv_folds=5):
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    scores = cross_val_score(model, X, y, cv=skf, scoring='accuracy')
    return np.mean(scores), np.std(scores)
