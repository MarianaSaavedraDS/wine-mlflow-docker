# config.py
CONFIG = {
    "experiment_name": "WineQuality_ML",
    "mlflow_tracking_uri": "http://localhost:5000",
    "mlflow_model_path": "model",  # Default artifact path for the final model
    "test_size": 0.2,
    "random_state": 42,
    "developer": "Mariana",
    "model_type": "RandomForest",  # Default, can be overridden by Optuna

    "n_trials": 20,  # Number of Optuna trials
    
    # Feature sets to test
    "feature_sets": {
    # "all_features": None,  # Use all features
    "top_3_features": ['alcohol', 'density', 'volatile_acidity'],
    "top_5_features": ['alcohol', 'density', 'volatile_acidity', 'chlorides', 'citric_acid'],
    # "top_7_features": ['alcohol', 'density', 'volatile_acidity', 'chlorides', 'citric_acid', 'fixed_acidity', 'free_sulfur_dioxide']
    },
    
    "resampling_strategies": ["none", "SMOTE"],

    "model_params": {
        "RandomForest": {
            "n_estimators": 100,
            "max_depth": None,
        },
        "DecisionTree": {
            "max_depth": 5,
        },
        "LogisticRegression": {
            "solver": "lbfgs",
            "max_iter": 1000,
        },
        "SVM": {
            "C": 1.0,
            "kernel": "rbf"
        },
        "KNN": {
            "n_neighbors": 5
        },
        "GradientBoosting": {
            "n_estimators": 100,
            "learning_rate": 0.1,
            "max_depth": 3
        },
        "XGBoost": {
            "n_estimators": 100,
            "learning_rate": 0.1,
            "max_depth": 3,
            "use_label_encoder": False,
            "eval_metric": "logloss"
        },
        "LightGBM": {
            "n_estimators": 100,
            "learning_rate": 0.1,
            "num_leaves": 31
        }
    }
}
