import os
import hashlib
import yaml
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient

from src.milk.clean import (
    get_feature_matrix_and_target,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    clean_dataframe,
)


def compute_sha256(filepath: str) -> str:
    """Compute SHA-256 hash of a file."""
    with open(filepath, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def load_params(config_path: str = "params.yaml") -> dict:
    """Load configuration from params.yaml using yaml.safe_load."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def build_pipeline(regressor) -> Pipeline:
    """Build preprocessing and regression pipeline."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ]
    )
    return Pipeline(steps=[("preprocessor", preprocessor), ("regressor", regressor)])


def train_and_track():
    params = load_params("params.yaml")
    train_path = params["data"]["raw_train_path"]
    data_sha = compute_sha256(train_path)

    # 1. Setup MLflow SQLite tracking
    tracking_uri = "sqlite:///mlflow.db"
    mlflow.set_tracking_uri(tracking_uri)
    experiment_name = params["models"]["experiment_name"]
    mlflow.set_experiment(experiment_name)

    # 2. Load & clean data
    raw_df = pd.read_csv(train_path)
    X, y = get_feature_matrix_and_target(raw_df)

    random_state = params["train"]["random_state"]
    test_size = params["train"]["test_size"]
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    models_to_run = [
        (
            "ridge",
            Ridge(alpha=params["models"]["ridge"]["alpha"]),
            {"model_type": "ridge", "alpha": params["models"]["ridge"]["alpha"]},
        ),
        (
            "random_forest",
            RandomForestRegressor(
                n_estimators=params["models"]["random_forest"]["n_estimators"],
                max_depth=params["models"]["random_forest"]["max_depth"],
                random_state=params["models"]["random_forest"]["random_state"],
            ),
            {
                "model_type": "random_forest",
                "n_estimators": params["models"]["random_forest"]["n_estimators"],
                "max_depth": params["models"]["random_forest"]["max_depth"],
            },
        ),
        (
            "gradient_boosting",
            GradientBoostingRegressor(
                n_estimators=params["models"]["gradient_boosting"]["n_estimators"],
                learning_rate=params["models"]["gradient_boosting"]["learning_rate"],
                max_depth=params["models"]["gradient_boosting"]["max_depth"],
                random_state=params["models"]["gradient_boosting"]["random_state"],
            ),
            {
                "model_type": "gradient_boosting",
                "n_estimators": params["models"]["gradient_boosting"]["n_estimators"],
                "learning_rate": params["models"]["gradient_boosting"]["learning_rate"],
                "max_depth": params["models"]["gradient_boosting"]["max_depth"],
            },
        ),
    ]

    runs_info = []

    for name, regressor, p_dict in models_to_run:
        with mlflow.start_run(run_name=name) as run:
            # Must log data_sha256 parameter in every run
            mlflow.log_param("data_sha256", data_sha)
            for k, v in p_dict.items():
                mlflow.log_param(k, v)

            # Build and fit pipeline
            pipeline = build_pipeline(regressor)
            pipeline.fit(X_train, y_train)

            # Evaluate
            preds = pipeline.predict(X_val)
            mae = float(mean_absolute_error(y_val, preds))
            rmse = float(root_mean_squared_error(y_val, preds))
            r2 = float(r2_score(y_val, preds))

            # Must log an MAE metric
            mlflow.log_metric("mae", mae)
            mlflow.log_metric("rmse", rmse)
            mlflow.log_metric("r2", r2)

            # Log model
            mlflow.sklearn.log_model(
                sk_model=pipeline,
                artifact_path="model",
                serialization_format="cloudpickle",
                input_example=X_val.head(2),
            )

            print(f"Run {name} (id={run.info.run_id}): MAE={mae:.2f}, R2={r2:.4f}")
            runs_info.append(
                {
                    "name": name,
                    "run_id": run.info.run_id,
                    "mae": mae,
                    "pipeline": pipeline,
                }
            )

    # Select best run by lowest MAE
    best_run = min(runs_info, key=lambda r: r["mae"])
    print(f"\nBest model: {best_run['name']} with MAE: {best_run['mae']:.2f}")

    # Register best model
    registered_name = params["models"]["registered_model_name"]
    model_uri = f"runs:/{best_run['run_id']}/model"
    reg_model = mlflow.register_model(model_uri, registered_name)

    client = MlflowClient()
    # Set alias champion on version 1
    client.set_registered_model_alias(
        name=registered_name,
        alias="champion",
        version=str(reg_model.version),
    )
    print(
        f"Registered model '{registered_name}' version {reg_model.version} with alias 'champion'"
    )

    # Save to models/model.joblib
    os.makedirs("models", exist_ok=True)
    model_path = "models/model.joblib"
    joblib.dump(best_run["pipeline"], model_path)
    print(f"Saved champion pipeline to {model_path}")

    # Update reports/findings.yaml tracking section
    update_findings_tracking(
        findings_path="reports/findings.yaml",
        experiment_name=experiment_name,
        best_run_id=best_run["run_id"],
        registered_model_name=registered_name,
        champion_version=int(reg_model.version),
    )

    return best_run


def update_findings_tracking(
    findings_path: str,
    experiment_name: str,
    best_run_id: str,
    registered_model_name: str,
    champion_version: int,
):
    with open(findings_path, "r") as f:
        findings = yaml.safe_load(f)

    findings["tracking"]["experiment_name"] = experiment_name
    findings["tracking"]["best_run_id"] = best_run_id
    findings["tracking"]["registered_model_name"] = registered_model_name
    findings["tracking"]["champion_version"] = champion_version

    with open(findings_path, "w") as f:
        yaml.safe_dump(findings, f, sort_keys=False)
    print(f"Updated {findings_path} with tracking info.")


if __name__ == "__main__":
    train_and_track()
