import pandas as pd
import argparse
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
)
from mlflow.models.signature import infer_signature
from config import CONFIG
from model import get_model
from utils import load_data, plot_confusion_matrix

import warnings
from sklearn.exceptions import UndefinedMetricWarning

warnings.filterwarnings("ignore", category=UndefinedMetricWarning)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_type", type=str, default=CONFIG["model_type"])
    parser.add_argument("--n_estimators", type=int, default=CONFIG["model_params"].get("RandomForest", {}).get("n_estimators", 100))
    return parser.parse_args()


def main():
    
    mlflow.set_tracking_uri(CONFIG["mlflow_tracking_uri"])

    args = parse_args()

    # Use model params from config or command line args
    model_type = args.model_type
    model_params = CONFIG["model_params"].get(model_type, {})
    if model_type == "RandomForest":
        model_params["n_estimators"] = args.n_estimators

    mlflow.set_experiment(CONFIG["experiment_name"])

    X, y, metadata, variables = load_data()
    y = y.values.ravel()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=CONFIG["test_size"],
        random_state=CONFIG["random_state"]
    )

    with mlflow.start_run(run_name=model_type):

        # Set tags from metadata + dev info
        mlflow.set_tag("dataset", metadata.get("name", "Unknown"))
        mlflow.set_tag("source_url", metadata.get("repository_url", "Unknown"))
        mlflow.set_tag("dataset_year", metadata.get("year_of_dataset_creation", "Unknown"))
        mlflow.set_tag("ml_task", ", ".join(metadata.get("tasks", [])))
        mlflow.set_tag("area", metadata.get("area", "Unknown"))
        mlflow.set_tag("developer", CONFIG["developer"])
        mlflow.set_tag("model_type", model_type)

        # Initialize and train model
        model = get_model(model_type, **model_params, random_state=CONFIG["random_state"])
        model.fit(X_train, y_train)

        preds = model.predict(X_test)

        # Core metrics
        acc = accuracy_score(y_test, preds)
        precision = precision_score(y_test, preds, average="macro", zero_division=0)
        recall = recall_score(y_test, preds, average="macro", zero_division=0)
        f1 = f1_score(y_test, preds, average="macro", zero_division=0)

        # AUC (if applicable)
        try:
            if hasattr(model, "predict_proba"):
                y_probs = model.predict_proba(X_test)
                if y_probs.shape[1] == 2:
                    auc = roc_auc_score(y_test, y_probs[:, 1])
                else:
                    auc = roc_auc_score(y_test, y_probs, multi_class="ovr", average="macro")
            else:
                auc = None
        except Exception:
            auc = None

        print(f"Accuracy: {acc:.4f}")
        print(f"Precision (macro): {precision:.4f}")
        print(f"Recall (macro): {recall:.4f}")
        print(f"F1 Score (macro): {f1:.4f}")
        if auc is not None:
            print(f"ROC AUC: {auc:.4f}")

        # Log parameters and metrics
        for k, v in model_params.items():
            mlflow.log_param(k, v)
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("precision_macro", precision)
        mlflow.log_metric("recall_macro", recall)
        mlflow.log_metric("f1_macro", f1)
        if auc is not None:
            mlflow.log_metric("roc_auc", auc)

        # Log model with signature and example
        input_example = X_test[:1]
        signature = infer_signature(X_test, model.predict(X_test))

        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path=CONFIG["mlflow_model_path"],
            input_example=input_example,
            signature=signature
        )

        # Log predictions CSV artifact
        pred_df = pd.DataFrame({"true": y_test, "pred": preds})
        pred_csv = "predictions.csv"
        pred_df.to_csv(pred_csv, index=False)
        mlflow.log_artifact(pred_csv)

        # Log classification report
        report = classification_report(y_test, preds)
        with open("classification_report.txt", "w") as f:
            f.write(report)
        mlflow.log_artifact("classification_report.txt")

        # Save and log confusion matrix artifact
        labels = sorted(list(set(y)))
        cm_path = plot_confusion_matrix(y_test, preds, labels)
        mlflow.log_artifact(cm_path)


if __name__ == "__main__":
    main()
