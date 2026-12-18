"""Reproducible evaluation for HeatLoad AI (UCI ENB2012, target Y1).

Produces:
- results/metrics_random_split.csv
- results/metrics_group_split.csv

Notes:
- Random split matches the notebook protocol (70/15/15, seed=42).
- Group split holds out whole geometries (X1-X5) to test generalization to unseen building forms.
- Metrics are computed for the shipped Booster (models/xgboost.json) and for reference baselines.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
try:
    import lightgbm as lgb
except Exception:
    lgb = None
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV, train_test_split

SEED = 42
FEATURES = [f"X{i}" for i in range(1, 9)]
TARGET = "Y1"
DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00242/ENB2012_data.xlsx"
ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "xgboost.json"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)


def metrics(y_true, pred) -> dict:
    return {
        "R2": round(float(r2_score(y_true, pred)), 4),
        "MAE": round(float(mean_absolute_error(y_true, pred)), 4),
        "RMSE": round(float(np.sqrt(mean_squared_error(y_true, pred))), 4),
        "MAPE_%": round(float(mean_absolute_percentage_error(y_true, pred) * 100), 4),
    }


def load_data() -> pd.DataFrame:
    df = pd.read_excel(DATA_URL)
    df.columns = FEATURES + ["Y1", "Y2"]
    df["geometry_key"] = df[["X1", "X2", "X3", "X4", "X5"]].astype(str).agg("|".join, axis=1)
    return df


def booster_predict(booster: xgb.Booster, x: pd.DataFrame) -> np.ndarray:
    return booster.predict(xgb.DMatrix(x[FEATURES], feature_names=FEATURES))


def main() -> None:
    df = load_data()
    booster = xgb.Booster()
    booster.load_model(str(MODEL_PATH))

    # Random split (notebook protocol)
    X, y = df[FEATURES], df[TARGET]
    X_train, X_rest, y_train, y_rest = train_test_split(X, y, test_size=0.30, random_state=SEED)
    X_val, X_test, y_val, y_test = train_test_split(X_rest, y_rest, test_size=0.50, random_state=SEED)

    rows = []
    rows.append({"scheme": "random_70_15_15", "split": "val", "model": "XGBoost (shipped artifact)", **metrics(y_val, booster_predict(booster, X_val))})
    rows.append({"scheme": "random_70_15_15", "split": "test", "model": "XGBoost (shipped artifact)", **metrics(y_test, booster_predict(booster, X_test))})

    baselines = [
        ("Ridge (linear)", Ridge(alpha=1.0)),
        ("RandomForest", RandomForestRegressor(n_estimators=400, random_state=SEED, n_jobs=-1)),
        ("GradientBoosting", GradientBoostingRegressor(random_state=SEED)),
        ("XGBoost (retrained ref)", xgb.XGBRegressor(
            n_estimators=404, max_depth=4, learning_rate=0.05, subsample=0.85,
            colsample_bytree=0.85, random_state=SEED, n_jobs=-1, tree_method="hist")),
    ]

    # LightGBM is tuned exactly as in model_training.ipynb when the optional
    # dependency is available. Without it, the other baselines still run.
    lgbm_params = None
    if lgb is not None:
        lgbm_space = {
            "n_estimators": [300, 600, 900],
            "num_leaves": [7, 15, 31],
            "learning_rate": [0.01, 0.03, 0.05, 0.1],
            "subsample": [0.7, 0.85, 1.0],
            "colsample_bytree": [0.7, 0.85, 1.0],
        }
        search = RandomizedSearchCV(
            lgb.LGBMRegressor(random_state=SEED, n_jobs=1, verbose=-1),
            lgbm_space,
            n_iter=30,
            scoring="neg_root_mean_squared_error",
            cv=KFold(5, shuffle=True, random_state=SEED),
            random_state=SEED,
            n_jobs=-1,
        )
        search.fit(X_train, y_train)
        lgbm_params = search.best_params_
        lgbm_ref = lgb.LGBMRegressor(
            **lgbm_params, random_state=SEED, n_jobs=-1, verbose=-1, subsample_freq=1
        )
        lgbm_ref.fit(
            X_train, y_train, eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        baselines.insert(3, ("LightGBM (tuned ref)", lgbm_ref))

    for name, model in baselines:
        if not name.startswith("LightGBM"):
            model.fit(X_train, y_train)
        rows.append({"scheme": "random_70_15_15", "split": "test", "model": name, **metrics(y_test, model.predict(X_test))})

    pd.DataFrame(rows).to_csv(RESULTS / "metrics_random_split.csv", index=False)

    # Group split by geometry (unseen geometries)
    geom_ids = sorted(df["geometry_key"].unique())
    test_geoms = {geom_ids[2], geom_ids[9]}
    val_geoms = {geom_ids[5], geom_ids[11]}
    train_geoms = [g for g in geom_ids if g not in test_geoms | val_geoms]
    m = df["geometry_key"]
    Xtr, ytr = df.loc[m.isin(train_geoms), FEATURES], df.loc[m.isin(train_geoms), TARGET]
    Xva, yva = df.loc[m.isin(val_geoms), FEATURES], df.loc[m.isin(val_geoms), TARGET]
    Xte, yte = df.loc[m.isin(test_geoms), FEATURES], df.loc[m.isin(test_geoms), TARGET]

    # NOTE: the shipped Booster was fit on the random 70% train split, which
    # contains rows from all 12 geometries. Evaluating it on held-out geometries
    # would leak those geometries and produce misleadingly high scores, so only
    # models refit without the held-out geometries are reported for group split.
    grows = []
    for name, model in baselines:
        if name.startswith("LightGBM") and lgb is not None:
            model.fit(
                Xtr, ytr, eval_set=[(Xva, yva)],
                callbacks=[lgb.early_stopping(50, verbose=False)],
            )
        else:
            model.fit(Xtr, ytr)
        grows.append({"scheme": "group_by_geometry", "split": "test", "model": name, "n_train_geoms": len(train_geoms), "n_test_geoms": len(test_geoms), **metrics(yte, model.predict(Xte))})

    pd.DataFrame(grows).to_csv(RESULTS / "metrics_group_split.csv", index=False)

    summary = {
        "rows": int(len(df)),
        "geometries": int(df["geometry_key"].nunique()),
        "features": FEATURES,
        "target": TARGET,
        "seed": SEED,
        "lightgbm_best_params": lgbm_params,
        "group_split": {"train_geoms": len(train_geoms), "val_geoms": len(val_geoms), "test_geoms": len(test_geoms)},
        "group_split_note": "Сохранённый артефакт обучался на случайном 70% split и видел строки всех 12 геометрий, поэтому его оценка на удержанных геометриях была бы утечкой; для group-split используются только модели, переобученные без удержанных геометрий.",
        "model_artifact": {
            "path": "models/xgboost.json",
            "best_iteration": booster.attr("best_iteration"),
            "best_score_validation_rmse": booster.attr("best_score"),
            "n_trees": len(booster.get_dump()),
        },
    }
    (RESULTS / "evaluation_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
