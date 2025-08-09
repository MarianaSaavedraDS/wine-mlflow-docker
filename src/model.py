from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

def get_model(model_type, random_state=42, **kwargs):
    if model_type == "RandomForest":
        return RandomForestClassifier(random_state=random_state, **kwargs)
    elif model_type == "DecisionTree":
        return DecisionTreeClassifier(random_state=random_state, **kwargs)
    elif model_type == "LogisticRegression":
        return LogisticRegression(random_state=random_state, **kwargs)
    elif model_type == "SVM":
        # Remove 'probability' from kwargs to avoid duplication error
        kwargs.pop("probability", None)
        return SVC(probability=True, random_state=random_state, **kwargs)
    elif model_type == "KNN":
        return KNeighborsClassifier(**kwargs)
    elif model_type == "GradientBoosting":
        return GradientBoostingClassifier(random_state=random_state, **kwargs)
    elif model_type == "XGBoost":
        kwargs.pop("random_state", None)  # avoid double random_state
        xgb_params = dict(
            use_label_encoder=False,
            eval_metric="logloss",
            random_state=random_state,
        )
        xgb_params.update(kwargs)
        return XGBClassifier(**xgb_params)
    elif model_type == "LightGBM":
        return LGBMClassifier(random_state=random_state, **kwargs)
    else:
        raise ValueError(f"Unsupported model type: {model_type}")
