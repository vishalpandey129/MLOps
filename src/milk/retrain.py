"""Stage 4: drift check, per-group MAE, retrain v2, promotion rule, holdout.

Run once from the repository root:  python -m src.milk.retrain
"""

import os
import shutil

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from mlflow.tracking import MlflowClient
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error

from src.milk.clean import FEATURES, GROUP_COL, NUMERIC_FEATURES, TARGET, clean_dataframe
from src.milk.monitor import mae_by_group, psi_table
from src.milk.train import compute_sha256, load_params


def split_later(later: pd.DataFrame, fraction: float):
    """Sort by date and cut into the first `fraction` and the rest."""
    later = later.sort_values(["date", "record_id"], kind="stable").reset_index(drop=True)
    cut = int(round(len(later) * fraction))
    return later.iloc[:cut], later.iloc[cut:]


def main():
    params = load_params("params.yaml")
    mon = params["monitoring"]
    paths = params["data"]
    registered_name = params["models"]["registered_model_name"]

    # ---- data ------------------------------------------------------------
    train = clean_dataframe(pd.read_csv(paths["raw_train_path"]), is_training=True)
    # later.csv is clean: no x10 fix, but same spelling clean-up / leak drop
    later = clean_dataframe(pd.read_csv(paths["raw_later_path"]), is_training=False)
    holdout = clean_dataframe(pd.read_csv(paths["holdout_path"]), is_training=False)

    # ---- v1 (the model from stage 2) ---------------------------------------
    # keep a copy of v1, because models/model.joblib is replaced if v2 wins
    v1_path = mon["v1_model_path"]
    if not os.path.exists(v1_path):
        shutil.copy(params["serve"]["model_path"], v1_path)
    v1 = joblib.load(v1_path)

    # ---- 1. PSI per numeric column (cleaned train vs later) ----------------
    psi = psi_table(train, later, NUMERIC_FEATURES, bins=mon["psi_bins"])
    most_drifted = max(psi, key=psi.get)
    print("PSI:", psi, "-> most drifted:", most_drifted)

    # ---- 2. v1 MAE on later.csv per village_cluster ------------------------
    by_group = mae_by_group(later[TARGET], v1.predict(later[FEATURES]), later[GROUP_COL])
    worst_group = max(by_group, key=by_group.get)
    print("v1 MAE by group:", by_group, "-> worst served:", worst_group)

    # ---- 3. retrain v2 on train + first 70% of later -----------------------
    later_fit, check = split_later(later, mon["later_train_fraction"])
    fit_df = pd.concat([train, later_fit], ignore_index=True)

    v2 = clone(v1)  # same pipeline and settings as v1, fresh (unfitted)
    v2.fit(fit_df[FEATURES], fit_df[TARGET])

    mae_v1 = float(mean_absolute_error(check[TARGET], v1.predict(check[FEATURES])))
    mae_v2 = float(mean_absolute_error(check[TARGET], v2.predict(check[FEATURES])))
    improvement = (mae_v1 - mae_v2) / mae_v1
    print(f"check rows={len(check)}  MAE v1={mae_v1:.3f}  v2={mae_v2:.3f}  "
          f"improvement={improvement:.1%}")

    # ---- 4. promotion rule --------------------------------------------------
    promote = mae_v2 <= (1 - mon["min_improvement"]) * mae_v1
    decision = "promote" if promote else "keep"
    print("decision:", decision)

    # ---- MLflow: log v2, register it as version 2 --------------------------
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(mon["retrain_experiment_name"])
    with mlflow.start_run(run_name="v2_retrain") as run:
        mlflow.log_param("data_sha256", compute_sha256(paths["raw_train_path"]))
        mlflow.log_param("later_sha256", compute_sha256(paths["raw_later_path"]))
        mlflow.log_param("model_type", type(v2.named_steps["regressor"]).__name__)
        mlflow.log_param("later_train_fraction", mon["later_train_fraction"])
        mlflow.log_param("n_train_rows", len(fit_df))
        mlflow.log_metric("mae_v1_on_check", mae_v1)
        mlflow.log_metric("mae_v2_on_check", mae_v2)
        mlflow.log_metric("mae_improvement", improvement)
        for col, value in psi.items():
            mlflow.log_metric(f"psi_{col}", value)
        for g, value in by_group.items():
            mlflow.log_metric(f"mae_v1_later_{g.replace(' ', '_')}", value)
        mlflow.set_tag("decision", decision)
        mlflow.sklearn.log_model(
            sk_model=v2,
            name="model",
            serialization_format="cloudpickle",
            input_example=check[FEATURES].head(2),
        )
        run_id = run.info.run_id

    version = mlflow.register_model(f"runs:/{run_id}/model", registered_name).version
    client = MlflowClient()
    client.set_model_version_tag(registered_name, version, "decision", decision)

    if promote:
        client.set_registered_model_alias(registered_name, "champion", version)
        joblib.dump(v2, params["serve"]["model_path"])
        champion, champion_version = v2, int(version)
    else:
        champion = v1
        champion_version = int(
            client.get_model_version_by_alias(registered_name, "champion").version
        )
    print(f"registered v2 as version {version}; champion is version {champion_version}")

    # ---- 5. holdout predictions with the champion --------------------------
    out = pd.DataFrame({
        "record_id": holdout["record_id"],
        "prediction": champion.predict(holdout[FEATURES]).round(2),
    })
    os.makedirs(os.path.dirname(mon["predictions_path"]), exist_ok=True)
    out.to_csv(mon["predictions_path"], index=False)
    print(f"wrote {len(out)} predictions to {mon['predictions_path']}")

    # ---- 6. fill reports/findings.yaml -------------------------------------
    path = "reports/findings.yaml"
    with open(path) as f:
        findings = yaml.safe_load(f)
    findings["tracking"]["champion_version"] = champion_version
    findings["monitoring"] = {
        "psi": psi,
        "most_drifted_feature": most_drifted,
        "mae_by_group": by_group,
        "worst_served_group": worst_group,
        "mae_v1_on_check": round(mae_v1, 4),
        "mae_v2_on_check": round(mae_v2, 4),
        "decision": decision,
    }
    with open(path, "w") as f:
        yaml.safe_dump(findings, f, sort_keys=False)
    print(f"updated {path}")


if __name__ == "__main__":
    main()
