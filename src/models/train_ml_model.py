"""
src/models/train_ml_model.py

Train and evaluate any sklearn-compatible classifier for the
plant recognition project.

Usage in notebooks:
    from src.models.train_ml_model import train_and_evaluate, save_model, load_model
"""

import pickle
import numpy as np
from pathlib import Path

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV
import pandas as pd
import numpy as np
import cv2
import matplotlib.pyplot as plt
import os
import pickle
from pathlib import Path
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.model_selection import cross_validate
from sklearn.model_selection import KFold
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler, normalize, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn import neighbors
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.ensemble import BaggingClassifier
from sklearn.ensemble import RandomForestClassifier
from src.visualization.visualize import plot_confusion_matrix, plot_classification_report


# ---------------------------------------------------------------------------
# Core: train + evaluate one model
# ---------------------------------------------------------------------------

def train_and_evaluate(model, X_train, X_test, y_train, y_test,
                       encoder, model_name="model",
                       fig_folder="../reports/figures",
                       save_suffix=""):
    """
    Fit a model, predict on the test set, print metrics, and save plots.

    Parameters
    ----------
    model       : sklearn estimator  — already instantiated, e.g. RandomForestClassifier()
    X_train     : np.ndarray
    X_test      : np.ndarray
    y_train     : np.ndarray         — integer encoded labels
    y_test      : np.ndarray         — integer encoded labels
    encoder     : fitted LabelEncoder
    model_name  : str                — used in filenames and print headers
    fig_folder  : str                — path to reports/figures
    save_suffix : str                — optional tag appended to saved filenames

    Returns
    -------
    model   : fitted estimator
    y_pred  : np.ndarray — predictions on X_test
    results : dict       — accuracy, precision, recall, f1 (macro)
    """
    print(f"\n{'='*60}")
    print(f"  {model_name.upper()}")
    print(f"{'='*60}")

    # --- Fit ---
    model.fit(X_train, y_train)

    # --- Predict ---
    y_pred = model.predict(X_test)

    # --- Metrics ---
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(
        y_test, y_pred,
        target_names=encoder.classes_,
        output_dict=True
    )

    print(f"Accuracy : {acc:.4f}")
    print(classification_report(y_test, y_pred, target_names=encoder.classes_))

    # --- Plots ---
    plot_classification_report(
        y_test, y_pred,
        class_names=encoder.classes_,
        model_name=model_name,
        split="test",
        fig_folder=fig_folder,
        save_suffix=save_suffix)

    plot_confusion_matrix(
        y_test, y_pred,
        class_names=encoder.classes_,
        title=f"{model_name} — Test Confusion Matrix",
        model_name=model_name,
        split="test",
        fig_folder=fig_folder,
        save_suffix=save_suffix
    )

    results = {
        "accuracy":  acc,
        "precision": report["macro avg"]["precision"],
        "recall":    report["macro avg"]["recall"],
        "f1":        report["macro avg"]["f1-score"],
    }

    return model, y_pred, results


# ---------------------------------------------------------------------------
# GridSearch wrapper
# ---------------------------------------------------------------------------

def grid_search(base_model, param_grid, X_train, y_train,
                cv=5, scoring='accuracy', n_jobs=-1, verbose=1):
    """
    Run GridSearchCV and return the best estimator + best params.

    Parameters
    ----------
    base_model : sklearn estimator
    param_grid : dict             — parameter grid, e.g. {'C': [0.1, 1, 10]}
    X_train    : np.ndarray
    y_train    : np.ndarray
    cv         : int              — number of cross-validation folds
    scoring    : str              — sklearn scoring metric
    n_jobs     : int              — parallel jobs (-1 = all cores)
    verbose    : int

    Returns
    -------
    best_model  : fitted estimator with best params
    best_params : dict
    """
    grid = GridSearchCV(
        estimator=base_model,
        param_grid=param_grid,
        cv=cv,
        scoring=scoring,
        n_jobs=n_jobs,
        verbose=verbose
    )
    grid.fit(X_train, y_train)

    print(f"\nBest params : {grid.best_params_}")
    print(f"Best CV score ({scoring}): {grid.best_score_:.4f}")

    return grid.best_estimator_, grid.best_params_


# ---------------------------------------------------------------------------
# Persist models
# ---------------------------------------------------------------------------

def save_model(model, path):
    """
    Serialise a fitted model to disk with pickle.

    Parameters
    ----------
    model : fitted sklearn estimator
    path  : str or Path — e.g. '../models/rf_model.pkl'
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'wb') as f:
        pickle.dump(model, f)
    print(f"Model saved: {path}")


def load_model(path):
    """
    Load a pickled model from disk.

    Parameters
    ----------
    path : str or Path

    Returns
    -------
    model : fitted sklearn estimator
    """
    with open(path, 'rb') as f:
        model = pickle.load(f)
    print(f"Model loaded: {path}")
    return model
