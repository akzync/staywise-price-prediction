
import argparse
import io
import os
import tempfile

import boto3
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from botocore.exceptions import ClientError
from lightgbm import LGBMRegressor
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder
from xgboost import XGBRegressor

# ----------------------------- CONFIG -----------------------------
BUCKET = "staywise-airbnb-akashprajapati-2026"
KEY = "airbnb/raw_data/listings.csv"
REGION = os.getenv("AWS_DEFAULT_REGION", "us-east-1")
ENDPOINT = os.getenv("S3_ENDPOINT_URL") or None  # leave unset for real AWS

TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT = "staywise-airbnb-price-prediction"
REGISTERED_NAME = "staywise-price-predictor"
SEED = 42


# ----------------------------- S3 -----------------------------
def s3_client():
    return boto3.client("s3", region_name=REGION, endpoint_url=ENDPOINT)


def upload_to_s3(path):
    s3 = s3_client()
    try:
        s3.head_bucket(Bucket=BUCKET)
    except ClientError:
        print(f"Bucket {BUCKET} not found, creating it in {REGION}...")
        if REGION == "us-east-1" or ENDPOINT:
            s3.create_bucket(Bucket=BUCKET)
        else:
            s3.create_bucket(Bucket=BUCKET, CreateBucketConfiguration={"LocationConstraint": REGION})
    s3.upload_file(path, BUCKET, KEY)
    print(f"Uploaded {path} -> s3://{BUCKET}/{KEY}")


def read_from_s3():
    body = s3_client().get_object(Bucket=BUCKET, Key=KEY)["Body"].read()
    df = pd.read_csv(io.BytesIO(body))
    print(f"Read s3://{BUCKET}/{KEY}: {df.shape}")
    return df


# ----------------------------- PREPROCESSING -----------------------------
NUMERIC = ["latitude", "longitude", "minimum_nights", "number_of_reviews", "reviews_per_month",
           "calculated_host_listings_count", "availability_365", "days_since_last_review",
           "dist_to_times_square_km", "name_length", "log_min_nights", "log_reviews"]
BINARY = ["has_reviews", "is_multi_listing_host", "name_missing"]
ONEHOT = ["neighbourhood_group", "room_type"]
TARGET_ENC = ["neighbourhood"]


def haversine_km(lat1, lon1, lat2=40.7580, lon2=-73.9855):  # default point: Times Square
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def clean_and_engineer(df):
    df = df.drop_duplicates(subset="id").copy()
    n0 = len(df)

    # Outliers: drop prices < $10 (incl. $0) and above the 99th percentile; drop stays > 1 year
    cap = df["price"].quantile(0.99)
    df = df[(df["price"] >= 10) & (df["price"] <= cap)]
    df = df[df["minimum_nights"] <= 365].copy()
    print(f"Outlier removal: {n0} -> {len(df)} rows (price cap ${cap:.0f})")

    # Missing values
    df["has_reviews"] = df["last_review"].notna().astype(int)
    df["reviews_per_month"] = df["reviews_per_month"].fillna(0.0)
    days = (pd.Timestamp("2019-07-08") - pd.to_datetime(df["last_review"], errors="coerce")).dt.days
    df["days_since_last_review"] = days.fillna(days.max())
    df["name_missing"] = df["name"].isna().astype(int)
    df["name_length"] = df["name"].fillna("").str.len()

    # Feature engineering
    df["dist_to_times_square_km"] = haversine_km(df["latitude"], df["longitude"])
    df["is_multi_listing_host"] = (df["calculated_host_listings_count"] > 1).astype(int)
    df["log_min_nights"] = np.log1p(df["minimum_nights"])
    df["log_reviews"] = np.log1p(df["number_of_reviews"])

    return df[NUMERIC + BINARY + ONEHOT + TARGET_ENC + ["price"]].reset_index(drop=True)


def preprocessor(scale=False):
    num = [("impute", SimpleImputer(strategy="median"))] + ([("scale", StandardScaler())] if scale else [])
    return ColumnTransformer([
        ("num", Pipeline(num), NUMERIC),
        ("bin", "passthrough", BINARY),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ONEHOT),
        ("te", TargetEncoder(target_type="continuous", random_state=SEED), TARGET_ENC),
    ], verbose_feature_names_out=False)


def wrap(estimator, scale=False):
    """Preprocessing + model; learns log(price), predicts in dollars."""
    pipe = Pipeline([("prep", preprocessor(scale)), ("model", estimator)])
    return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)


# ----------------------------- MODELS -----------------------------
def candidates():
    return {
        "ridge": (wrap(Ridge(alpha=10), scale=True), {"alpha": 10}),
        "random_forest": (wrap(RandomForestRegressor(n_estimators=100, max_depth=16, min_samples_leaf=3,
                                                     n_jobs=-1, random_state=SEED)),
                          {"n_estimators": 100, "max_depth": 16, "min_samples_leaf": 3}),
        "xgboost": (wrap(XGBRegressor(n_estimators=400, learning_rate=0.04, max_depth=8, subsample=0.8,
                                      colsample_bytree=0.7, min_child_weight=3, n_jobs=-1, random_state=SEED)),
                    {"n_estimators": 400, "learning_rate": 0.04, "max_depth": 8}),
        "lightgbm": (wrap(LGBMRegressor(n_estimators=600, learning_rate=0.04, num_leaves=63, subsample=0.8,
                                        subsample_freq=1, colsample_bytree=0.8, importance_type="gain",
                                        n_jobs=-1, random_state=SEED, verbose=-1)),
                     {"n_estimators": 600, "learning_rate": 0.04, "num_leaves": 63}),
    }


def metrics(y, p, prefix):
    return {f"{prefix}_rmse": float(np.sqrt(mean_squared_error(y, p))),
            f"{prefix}_mae": float(mean_absolute_error(y, p)),
            f"{prefix}_r2": float(r2_score(y, p))}


def plots(name, y, p, model, tmp):
    paths = []
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    ax[0].scatter(y, p, s=4, alpha=0.3)
    ax[0].plot([0, y.max()], [0, y.max()], "r--")
    ax[0].set(xlabel="Actual ($)", ylabel="Predicted ($)", title=f"{name}: actual vs predicted")
    ax[1].hist(y - p, bins=60)
    ax[1].set(title="Residuals ($)")
    fig.tight_layout()
    paths.append(os.path.join(tmp, "actual_vs_predicted.png"))
    fig.savefig(paths[-1], dpi=110)
    plt.close(fig)

    est = model.regressor_.named_steps["model"]
    imp = getattr(est, "feature_importances_", None)
    if imp is None and hasattr(est, "coef_"):
        imp = np.abs(est.coef_)
    if imp is not None:
        names = model.regressor_.named_steps["prep"].get_feature_names_out()
        top = pd.Series(imp, index=names).sort_values().tail(15)
        fig, ax = plt.subplots(figsize=(7, 5))
        top.plot.barh(ax=ax, title=f"{name}: top features")
        fig.tight_layout()
        paths.append(os.path.join(tmp, "feature_importance.png"))
        fig.savefig(paths[-1], dpi=110)
        plt.close(fig)
    return paths


# ----------------------------- TRAIN + MLFLOW -----------------------------
def train_all():
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)

    df = clean_and_engineer(read_from_s3())
    X, y = df.drop(columns="price"), df["price"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED)

    for name, (model, params) in candidates().items():
        with mlflow.start_run(run_name=name):
            print(f"\n=== {name} ===")
            mlflow.log_params({"model_name": name, **params, "data": f"s3://{BUCKET}/{KEY}",
                               "n_train": len(X_tr), "n_test": len(X_te), "target_transform": "log1p"})

            # 5-fold CV on the training set (used to pick the best model)
            cv = cross_validate(model, X_tr, y_tr, cv=5,
                                scoring=("neg_root_mean_squared_error", "neg_mean_absolute_error", "r2"))
            mlflow.log_metrics({"cv_rmse": float(-cv["test_neg_root_mean_squared_error"].mean()),
                                "cv_mae": float(-cv["test_neg_mean_absolute_error"].mean()),
                                "cv_r2": float(cv["test_r2"].mean())})

            # Fit on full train set, evaluate on held-out test set
            model.fit(X_tr, y_tr)
            p_te = np.clip(model.predict(X_te), 0, None)
            p_tr = np.clip(model.predict(X_tr), 0, None)
            m = {**metrics(y_tr, p_tr, "train"), **metrics(y_te, p_te, "test")}
            mlflow.log_metrics(m)
            print(f"cv_rmse={-cv['test_neg_root_mean_squared_error'].mean():.2f}  "
                  f"test_rmse={m['test_rmse']:.2f}  test_mae={m['test_mae']:.2f}  test_r2={m['test_r2']:.3f}")

            with tempfile.TemporaryDirectory() as tmp:
                for path in plots(name, y_te.values, p_te, model, tmp):
                    mlflow.log_artifact(path, "plots")
            sig = infer_signature(X_te.head(100), model.predict(X_te.head(100)))
            mlflow.sklearn.log_model(model, name="model", signature=sig,
                                     serialization_format="cloudpickle")


def register_best():
    client = MlflowClient()
    exp = client.get_experiment_by_name(EXPERIMENT)
    runs = client.search_runs([exp.experiment_id], order_by=["metrics.cv_rmse ASC"])

    print(f"\n{'model':<16}{'cv_rmse':>9}{'test_rmse':>11}{'test_mae':>10}{'test_r2':>9}")
    for r in runs:
        mt = r.data.metrics
        print(f"{r.data.params['model_name']:<16}{mt['cv_rmse']:>9.2f}{mt['test_rmse']:>11.2f}"
              f"{mt['test_mae']:>10.2f}{mt['test_r2']:>9.3f}")

    best = runs[0]  # lowest CV RMSE (the test set is not used for selection)
    mv = mlflow.register_model(f"runs:/{best.info.run_id}/model", REGISTERED_NAME)
    client.set_registered_model_alias(REGISTERED_NAME, "champion", mv.version)
    print(f"\nRegistered '{REGISTERED_NAME}' v{mv.version} ({best.data.params['model_name']}) "
          f"with alias 'champion'")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", help="local raw CSV to upload to S3 first (only needed once)")
    args = ap.parse_args()
    if args.csv:
        upload_to_s3(args.csv)
    train_all()
    register_best()
