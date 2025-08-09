# src/train_Optuna.py
"""
Optuna training script that:
 - reads runtime config from env vars / CLI
 - evaluates each trial with Stratified K-Fold CV
 - logs trial params & CV metrics to MLflow
 - after optimization, fits the best model on full data and logs it to MLflow
"""

import argparse
import os
import logging
import json
import tempfile

import optuna
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score

from config import CONFIG
from model import get_model
from utils import load_data

# ---------- Logging ----------
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# ---------- Helpers to read env / config ----------
def _get_env_int(name, default):
    val = os.getenv(name)
    return int(val) if val is not None else int(default)

def _get_env_str(name, default):
    return os.getenv(name) or default

# ---------- Read config from env vars (fall back to CONFIG) ----------
MLFLOW_TRACKING_URI = _get_env_str("MLFLOW_TRACKING_URI", CONFIG.get("mlflow_tracking_uri"))
EXPERIMENT_NAME = _get_env_str("MLFLOW_EXPERIMENT_NAME", os.getenv("EXPERIMENT_NAME") or CONFIG.get("experiment_name"))
DEFAULT_N_TRIALS = _get_env_int("N_TRIALS", CONFIG.get("n_trials", 20))
DEFAULT_CV_FOLDS = _get_env_int("CV_FOLDS", 5)
DEFAULT_CV_N_JOBS = _get_env_int("CV_N_JOBS", 1)
RANDOM_STATE = _get_env_int("RANDOM_STATE", CONFIG.get("random_state", 42))

# ---------- Main ----------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_trials", type=int, default=None, help="Number of Optuna trials (overrides env N_TRIALS)")
    parser.add_argument("--cv_folds", type=int, default=None, help="Number of CV folds (overrides env CV_FOLDS)")
    parser.add_argument("--cv_n_jobs", type=int, default=None, help="n_jobs for cross_val_score (overrides env CV_N_JOBS)")
    parser.add_argument("--random_state", type=int, default=None, help="Random state override")
    args = parser.parse_args()

    n_trials = args.n_trials or DEFAULT_N_TRIALS
    cv_folds = args.cv_folds or DEFAULT_CV_FOLDS
    cv_n_jobs = args.cv_n_jobs or DEFAULT_CV_N_JOBS
    random_state = args.random_state or RANDOM_STATE

    logger.info("MLflow tracking URI: %s", MLFLOW_TRACKING_URI)
    logger.info("Experiment name: %s", EXPERIMENT_NAME)
    logger.info("n_trials=%s, cv_folds=%s, cv_n_jobs=%s, random_state=%s",
                n_trials, cv_folds, cv_n_jobs, random_state)

    # Set MLflow tracking & experiment
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    # load data once (objective will call load_data again to avoid accidental reuse)
    # but we will not rely on the dataset object shape; objective handles its own loading.
    # define objective after config so it can capture cv_folds, cv_n_jobs, random_state
    def objective(trial):
        model_type = trial.suggest_categorical(
            "model_type",
            ["RandomForest", "DecisionTree", "LogisticRegression", "SVM", "KNN", "GradientBoosting", "XGBoost", "LightGBM"]
        )

        kwargs = {}
        # hyperparameter search space per model
        if model_type == "RandomForest":
            kwargs["n_estimators"] = trial.suggest_int("n_estimators", 10, 200)
            # allow None or int for max_depth
            max_d = trial.suggest_int("max_depth", 2, 50)
            kwargs["max_depth"] = None if max_d == 50 else max_d
        elif model_type == "DecisionTree":
            kwargs["max_depth"] = trial.suggest_int("max_depth", 2, 50)
        elif model_type == "LogisticRegression":
            kwargs["C"] = trial.suggest_float("C", 1e-4, 10.0, log=True)
            kwargs["solver"] = "lbfgs"
        elif model_type == "SVM":
            kwargs["C"] = trial.suggest_float("C", 1e-4, 10.0, log=True)
            kwargs["kernel"] = trial.suggest_categorical("kernel", ["linear", "rbf", "poly"])
            # probability handled in get_model
        elif model_type == "KNN":
            kwargs["n_neighbors"] = trial.suggest_int("n_neighbors", 1, 20)
        elif model_type == "GradientBoosting":
            kwargs["learning_rate"] = trial.suggest_float("learning_rate", 0.01, 0.3)
            kwargs["n_estimators"] = trial.suggest_int("n_estimators", 10, 200)
            kwargs["max_depth"] = trial.suggest_int("max_depth", 2, 30)
        elif model_type == "XGBoost":
            kwargs["learning_rate"] = trial.suggest_float("learning_rate", 0.01, 0.3)
            kwargs["n_estimators"] = trial.suggest_int("n_estimators", 10, 200)
            kwargs["max_depth"] = trial.suggest_int("max_depth", 2, 30)
            kwargs["use_label_encoder"] = False
            kwargs["eval_metric"] = "logloss"
        elif model_type == "LightGBM":
            kwargs["learning_rate"] = trial.suggest_float("learning_rate", 0.01, 0.3)
            kwargs["n_estimators"] = trial.suggest_int("n_estimators", 10, 200)
            kwargs["num_leaves"] = trial.suggest_int("num_leaves", 10, 200)
        else:
            raise ValueError(f"Unsupported model type: {model_type}")

        run_name = f"trial_{trial.number}_{model_type}"
        # load dataset fresh inside each trial
        data = load_data()
        if not (isinstance(data, (list, tuple)) and len(data) >= 2):
            raise ValueError("utils.load_data must return X, y (and optionally other values)")
        X, y = data[0], data[1]
        X = np.asarray(X)
        y = np.asarray(y)

        # build estimator (do NOT fit here - cross_val_score will fit inside CV)
        model = get_model(model_type, random_state=random_state, **kwargs)

        skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
        # evaluate with CV (n_jobs can be controlled with CV_N_JOBS env or CLI)
        scores = cross_val_score(model, X, y, cv=skf, scoring="accuracy", n_jobs=cv_n_jobs)

        mean_acc = float(np.mean(scores))
        std_acc = float(np.std(scores))

        # log trial run to MLflow (do not try to log the unfitted model)
        with mlflow.start_run(run_name=run_name):
            mlflow.log_params(trial.params)
            mlflow.log_metric("cv_accuracy_mean", mean_acc)
            mlflow.log_metric("cv_accuracy_std", std_acc)
            mlflow.set_tag("model_type", model_type)

        # return metric to Optuna
        return mean_acc

    # run the study
    logger.info("Starting Optuna study (n_trials=%s)...", n_trials)
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)

    # report best trial
    logger.info("Best trial value (mean CV accuracy): %s", study.best_value)
    logger.info("Best trial params: %s", study.best_params)

    # Fit best model on full dataset and log it as final artifact
    final_data = load_data()
    if not (isinstance(final_data, (list, tuple)) and len(final_data) >= 2):
        raise ValueError("utils.load_data must return X, y (and optionally other values)")
    X_full, y_full = np.asarray(final_data[0]), np.asarray(final_data[1])

    best_params = dict(study.best_params)
    best_model_type = best_params.pop("model_type")
    final_model = get_model(best_model_type, random_state=random_state, **best_params)
    final_model.fit(X_full, y_full)

    # log final model and artifacts to mlflow
    with mlflow.start_run(run_name="best_model_final"):
        mlflow.log_params(best_params)
        mlflow.log_metric("best_cv_accuracy", float(study.best_value))
        mlflow.set_tag("best_model_type", best_model_type)
        mlflow.sklearn.log_model(final_model, artifact_path="best_model")

        # save optuna trials dataframe and log as artifact
        try:
            df = study.trials_dataframe()
            tmp_csv = os.path.join(tempfile.gettempdir(), "optuna_trials.csv")
            df.to_csv(tmp_csv, index=False)
            mlflow.log_artifact(tmp_csv, artifact_path="optuna")
        except Exception as e:
            logger.warning("Could not save trials dataframe: %s", e)

    # also print final summary
    print("\n=== OPTUNA SUMMARY ===")
    print("Best CV accuracy:", study.best_value)
    print("Best params:")
    for k, v in study.best_params.items():
        print(f"  {k}: {v}")
    print("======================")

if __name__ == "__main__":
    main()
