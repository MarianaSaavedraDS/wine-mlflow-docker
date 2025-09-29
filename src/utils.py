# src/utils.py
from ucimlrepo import fetch_ucirepo
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import numpy as np
import os

def load_data():
    """
    Load the Wine Quality dataset from UCI ML Repo.
    Returns:
        X (pd.DataFrame): Features
        y (pd.Series): Target as 1D array-like
        metadata: Dataset metadata
        variables: Dataset variables
    """
    wine_quality = fetch_ucirepo(id=186)
    X = wine_quality.data.features
    y = wine_quality.data.targets.squeeze()  # flatten target
    return X, y, wine_quality.metadata, wine_quality.variables

def plot_confusion_matrix(y_true, y_pred, labels, save_path="confusion_matrix.png"):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    
    with np.errstate(divide="ignore", invalid="ignore"):
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        cm_normalized = np.nan_to_num(cm_normalized)  # replace NaN/inf with 0

    plt.figure(figsize=(8,6))
    for i in range(len(labels)):
        for j in range(len(labels)):
            plt.text(j + 0.5, i + 0.5, f"{cm_normalized[i, j]*100:.1f}%\n({cm[i, j]})",
                     ha="center", va="center", color="black")
    
    sns.heatmap(cm_normalized, annot=False, cmap="Blues", xticklabels=labels, yticklabels=[f"{l} ({sum(y_true==l)})" for l in labels])
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    return save_path
