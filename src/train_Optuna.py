# src/train_Optuna.py
"""
Optuna training script with:
 - MLflow logging
 - Stratified K-Fold CV
 - Pruning of unpromising trials
 - Feature subset and resampling as tags for the best model
 - Confusion matrix logging
"""

import argparse
import os
import logging
import tempfile

import optuna
from optuna.samplers import TPESampler
from optuna.pruners import MedianPruner
import mlflow
import mlflow.sklearn
import numpy as np

from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder
from collections import Counter
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline

from config import CONFIG
from model import get_model
from utils import load_data, plot_confusion_matrix

# ---------- Logging ----------
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# ---------- Helpers to read env / config ----------
def _get_env_int(name, default):
    val = os.getenv(name)
    return int(val) if val is not None else int(default)

def _get_env_str(name, default):
    return os.getenv(name) or default

# ---------- Read config ----------
MLFLOW_TRACKING_URI = _get_env_str("MLFLOW_TRACKING_URI", CONFIG.get("mlflow_tracking_uri"))
EXPERIMENT_NAME = _get_env_str("MLFLOW_EXPERIMENT_NAME", os.getenv("EXPERIMENT_NAME") or CONFIG.get("experiment_name"))
DEFAULT_N_TRIALS = _get_env_int("N_TRIALS", CONFIG.get("n_trials", 20))
DEFAULT_CV_FOLDS = _get_env_int("CV_FOLDS", 5)
DEFAULT_CV_N_JOBS = _get_env_int("CV_N_JOBS", 1)
RANDOM_STATE = _get_env_int("RANDOM_STATE", CONFIG.get("random_state", 42))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_trials", type=int, default=None)
    parser.add_argument("--cv_folds", type=int, default=None)
    parser.add_argument("--cv_n_jobs", type=int, default=None)
    parser.add_argument("--random_state", type=int, default=None)
    args = parser.parse_args()

    n_trials = args.n_trials or DEFAULT_N_TRIALS
    cv_folds = args.cv_folds or DEFAULT_CV_FOLDS
    cv_n_jobs = args.cv_n_jobs or DEFAULT_CV_N_JOBS
    random_state = args.random_state or RANDOM_STATE

    logger.info("MLflow tracking URI: %s", MLFLOW_TRACKING_URI)
    logger.info("Experiment name: %s", EXPERIMENT_NAME)
    logger.info("n_trials=%s, cv_folds=%s, cv_n_jobs=%s, random_state=%s",
                n_trials, cv_folds, cv_n_jobs, random_state)

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    feature_sets = CONFIG.get("feature_sets", {"all_features": None})
    resampling_options = CONFIG.get("resampling_strategies", ["none"])

    # ---------- Optuna objective ----------
    def objective(trial):
        # Limit search space per model for faster runs
        model_choices = ["RandomForest", "DecisionTree", "KNN", "XGBoost"]
        model_type = trial.suggest_categorical("model_type", model_choices)

        kwargs = {}
        if model_type == "RandomForest":
            kwargs["n_estimators"] = trial.suggest_int("n_estimators", 50, 150)
            max_d = trial.suggest_int("max_depth", 5, 25)
            kwargs["max_depth"] = None if max_d >= 25 else max_d
        elif model_type == "DecisionTree":
            kwargs["max_depth"] = trial.suggest_int("max_depth", 3, 20)
        elif model_type == "KNN":
            kwargs["n_neighbors"] = trial.suggest_int("n_neighbors", 3, 15)
        elif model_type == "XGBoost":
            kwargs["learning_rate"] = trial.suggest_float("learning_rate", 0.05, 0.3)
            kwargs["n_estimators"] = trial.suggest_int("n_estimators", 50, 150)
            kwargs["max_depth"] = trial.suggest_int("max_depth", 3, 10)
            kwargs["use_label_encoder"] = False
            kwargs["eval_metric"] = "mlogloss"

        run_name = f"trial_{trial.number}_{model_type}"

        # Load data
        X_df, y, _, _ = load_data()
        X = X_df.copy()

        # Feature subset
        feat_set_name = trial.suggest_categorical("feature_set", list(feature_sets.keys()))
        selected_features = feature_sets[feat_set_name]
        if selected_features is not None:
            X = X[selected_features]
        X = np.asarray(X)
        y = np.asarray(y)

        # Encode labels for models like XGBoost
        le = LabelEncoder()
        y = le.fit_transform(y)

        # Resampling
        resampling_choice = trial.suggest_categorical("resampling", resampling_options)
        if resampling_choice != "none":
            steps = []
            if resampling_choice == "SMOTE":
                min_class_size = max(2, min(Counter(y).values()))
                k_neighbors = max(1, min(min_class_size - 1, 5))
                steps.append(("smote", SMOTE(random_state=random_state, k_neighbors=k_neighbors)))
            elif resampling_choice == "UnderSampler":
                steps.append(("under", RandomUnderSampler(random_state=random_state)))
            if steps:
                pipeline = Pipeline(steps)
                X, y = pipeline.fit_resample(X, y)

        model = get_model(model_type, random_state=random_state, **kwargs)

        # CV with pruning
        skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
        scores = []
        for train_idx, valid_idx in skf.split(X, y):
            X_train, X_valid = X[train_idx], X[valid_idx]
            y_train, y_valid = y[train_idx], y[valid_idx]
            model.fit(X_train, y_train)
            acc = model.score(X_valid, y_valid)
            scores.append(acc)
            # Prune if mean score is too low
            trial.report(np.mean(scores), step=len(scores))
            if trial.should_prune():
                raise optuna.exceptions.TrialPruned()

        mean_acc = float(np.mean(scores))
        std_acc = float(np.std(scores))

        # MLflow logging
        with mlflow.start_run(run_name=run_name, nested=True):
            mlflow.log_params(trial.params)
            mlflow.set_tag("model_type", model_type)
            mlflow.set_tag("feature_set", feat_set_name)
            mlflow.set_tag("resampling", resampling_choice)
            mlflow.log_metric("cv_accuracy_mean", mean_acc)
            mlflow.log_metric("cv_accuracy_std", std_acc)

        return mean_acc

    # ---------- Run study ----------
    logger.info("Starting Optuna study with pruning...")
    sampler = TPESampler(seed=random_state)
    pruner = MedianPruner(n_startup_trials=2, n_warmup_steps=1, interval_steps=1)
    study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    logger.info("Best trial value: %s", study.best_value)
    logger.info("Best trial params: %s", study.best_params)

    # ---------- Fit best model ----------
    X_full_df, y_full, _, _ = load_data()
    X_full = X_full_df.values
    y_full = np.asarray(y_full)
    le_full = LabelEncoder()
    y_full = le_full.fit_transform(y_full)

    X_train, X_test, y_train, y_test = train_test_split(
        X_full, y_full, test_size=CONFIG.get("test_size", 0.2), stratify=y_full, random_state=random_state
    )

    best_params = dict(study.best_params)
    best_model_type = best_params.pop("model_type")
    best_feat_set = best_params.pop("feature_set", "all_features")
    best_resampling = best_params.pop("resampling", "none")

    # Apply feature set
    if best_feat_set != "all_features" and best_feat_set in CONFIG["feature_sets"]:
        sel_feats = CONFIG["feature_sets"][best_feat_set]
        if sel_feats is not None:
            cols_idx = [X_full_df.columns.get_loc(f) for f in sel_feats]
            X_train = X_train[:, cols_idx]
            X_test = X_test[:, cols_idx]

    # Apply resampling on training set
    if best_resampling != "none":
        steps = []
        if best_resampling == "SMOTE":
            min_class_size = max(2, min(Counter(y_train).values()))
            k_neighbors = max(1, min(min_class_size - 1, 5))
            steps.append(("smote", SMOTE(random_state=random_state, k_neighbors=k_neighbors)))
        elif best_resampling == "UnderSampler":
            steps.append(("under", RandomUnderSampler(random_state=random_state)))
        if steps:
            pipeline = Pipeline(steps)
            X_train, y_train = pipeline.fit_resample(X_train, y_train)

    final_model = get_model(best_model_type, random_state=random_state, **best_params)
    final_model.fit(X_train, y_train)

    # ---------- Log final model ----------
    with mlflow.start_run(run_name="best_model_final"):
        mlflow.log_params({"model_type": best_model_type, **best_params})
        mlflow.set_tag("best_model_type", best_model_type)
        mlflow.set_tag("best_feature_set", best_feat_set)
        mlflow.set_tag("best_resampling", best_resampling)
        mlflow.log_metric("best_cv_accuracy", float(study.best_value))
        mlflow.sklearn.log_model(final_model, artifact_path=CONFIG.get("mlflow_model_path", "model"))

        y_pred = final_model.predict(X_test)
        labels = np.arange(len(le_full.classes_))
        cm_path = plot_confusion_matrix(y_test, y_pred, labels, save_path="confusion_matrix.png")
        mlflow.log_artifact(cm_path, artifact_path="plots")

        # Save Optuna trials
        try:
            df = study.trials_dataframe()
            tmp_csv = os.path.join(tempfile.gettempdir(), "optuna_trials.csv")
            df.to_csv(tmp_csv, index=False)
            mlflow.log_artifact(tmp_csv, artifact_path="optuna")
        except Exception as e:
            logger.warning("Could not save trials dataframe: %s", e)

    print("\n=== OPTUNA SUMMARY ===")
    print("Best CV accuracy:", study.best_value)
    print("Best params:", study.best_params)

if __name__ == "__main__":
    main()
