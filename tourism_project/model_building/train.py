import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import make_column_transformer
from sklearn.pipeline import make_pipeline
import xgboost as xgb
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    classification_report, roc_auc_score,
    accuracy_score, precision_score, recall_score, f1_score,
)
import joblib
import os
import mlflow

# MLflow server is started by GitHub Actions before this script runs
mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("tourism-package-pipeline")

# ── Load train/test splits (passed from the data-prep job as artifacts) ───────
Xtrain = pd.read_csv("Xtrain.csv")
Xtest  = pd.read_csv("Xtest.csv")
ytrain = pd.read_csv("ytrain.csv").squeeze()
ytest  = pd.read_csv("ytest.csv").squeeze()

# ── Feature definitions ───────────────────────────────────────────────────────
numeric_features = [
    "Age", "CityTier", "DurationOfPitch", "NumberOfPersonVisiting",
    "NumberOfFollowups", "PreferredPropertyStar", "NumberOfTrips",
    "Passport", "PitchSatisfactionScore", "OwnCar",
    "NumberOfChildrenVisiting", "MonthlyIncome",
]
categorical_features = [
    "TypeofContact", "Occupation", "Gender",
    "ProductPitched", "MaritalStatus", "Designation",
]

# ── Handle class imbalance ────────────────────────────────────────────────────
class_weight = ytrain.value_counts()[0] / ytrain.value_counts()[1]
print(f"scale_pos_weight: {class_weight:.2f}")

# ── Preprocessing + model pipeline ───────────────────────────────────────────
preprocessor = make_column_transformer(
    (StandardScaler(), numeric_features),
    (OneHotEncoder(handle_unknown="ignore"), categorical_features),
)
xgb_model = xgb.XGBClassifier(
    scale_pos_weight=class_weight, random_state=42, eval_metric="logloss"
)

# Small grid — fast enough to run on GitHub Actions free tier
param_grid = {
    "xgbclassifier__n_estimators": [50, 100],
    "xgbclassifier__max_depth": [2, 3],
    "xgbclassifier__learning_rate": [0.05, 0.1],
}

pipeline = make_pipeline(preprocessor, xgb_model)

with mlflow.start_run():
    grid = GridSearchCV(pipeline, param_grid, cv=5, scoring="recall", n_jobs=-1)
    grid.fit(Xtrain, ytrain)

    # Log every parameter combination tried during grid search
    results = grid.cv_results_
    for i in range(len(results["params"])):
        with mlflow.start_run(nested=True):
            mlflow.log_params(results["params"][i])
            mlflow.log_metric("mean_recall_cv", results["mean_test_score"][i])

    best_model = grid.best_estimator_
    print("Best params:", grid.best_params_)
    mlflow.log_params(grid.best_params_)

    # ── Evaluate ──────────────────────────────────────────────────────────────
    y_pred = best_model.predict(Xtest)
    y_prob = best_model.predict_proba(Xtest)[:, 1]

    acc  = accuracy_score(ytest, y_pred)
    prec = precision_score(ytest, y_pred)
    rec  = recall_score(ytest, y_pred)
    f1   = f1_score(ytest, y_pred)
    auc  = roc_auc_score(ytest, y_prob)

    mlflow.log_metrics({
        "test_accuracy":  acc,
        "test_precision": prec,
        "test_recall":    rec,
        "test_f1":        f1,
        "test_roc_auc":   auc,
    })

    print("\nTest Set Performance:")
    print(classification_report(ytest, y_pred, target_names=["Not Purchased", "Purchased"]))
    print(f"ROC-AUC: {auc:.4f}")

    # ── Save best model ───────────────────────────────────────────────────────
    os.makedirs("tourism_project/deployment", exist_ok=True)
    model_path = "tourism_project/deployment/best_tourism_model_v1.joblib"
    joblib.dump(best_model, model_path)
    mlflow.log_artifact(model_path, artifact_path="model")
    print(f"\nModel saved to {model_path}")
