import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

from config import (
    ARTIFACTS_DIR,
    BINARY_FEATURES,
    DATASET_FILE,
    FEATURE_COLS,
    METRICS_PATH,
    NUMERIC_FEATURES,
    PIPELINE_PATH,
    RANDOM_STATE,
    SAMPLES_PATH,
    TARGET_COL,
    TEST_SIZE,
)


def load_and_clean_raw(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]

    for col in NUMERIC_FEATURES + [TARGET_COL]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    for col in BINARY_FEATURES:
        df[col] = df[col].astype(str).str.strip().replace({"nan": np.nan, "None": np.nan})

    rows_before = len(df)
    df = df.dropna(subset=[TARGET_COL]).reset_index(drop=True)
    rows_after = len(df)

    print(f"Baris awal: {rows_before} | Dihapus (target kosong): {rows_before - rows_after} | Tersisa: {rows_after}")
    return df[FEATURE_COLS + [TARGET_COL]]


def build_preprocessor() -> ColumnTransformer:
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    binary_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OrdinalEncoder(
                    categories=[["No", "Yes"], ["No", "Yes"]],
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("bin", binary_transformer, BINARY_FEATURES),
        ]
    )


def evaluate_predictions(y_test: pd.Series, y_pred: np.ndarray) -> dict:
    return {
        "mae": round(float(mean_absolute_error(y_test, y_pred)), 4),
        "rmse": round(float(np.sqrt(mean_squared_error(y_test, y_pred))), 4),
        "r2": round(float(r2_score(y_test, y_pred)), 4),
    }


def save_evaluation_charts(
    y_test: pd.Series,
    y_pred_rf: np.ndarray,
    best_rf: Pipeline,
    comparison_df: pd.DataFrame,
) -> None:
    # 1. Grafik Scatter: Aktual vs Prediksi (Random Forest)
    fig, ax = plt.subplots(figsize=(6.5, 5.2), dpi=200)
    ax.scatter(y_test, y_pred_rf, alpha=0.35, color="#2563EB", edgecolors="none", s=22, label=f"Data Uji (n={len(y_test)})")
    lims = [1.0, 5.0]
    ax.plot(lims, lims, "--", color="#DC2626", linewidth=1.6, label="Prediksi Ideal (y = x)")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_title("Perbandingan Rating Aktual vs Prediksi (Random Forest)", fontsize=11, fontweight="bold", pad=10)
    ax.set_xlabel("Rating Aktual (Zomato)", fontsize=10)
    ax.set_ylabel("Rating Prediksi Model", fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="upper left", frameon=True)
    plt.tight_layout()
    plt.savefig(ARTIFACTS_DIR / "actual_vs_predicted.png")
    plt.close(fig)

    # 2. Grafik Batang: Feature Importance (Random Forest)
    importances = best_rf.named_steps["regressor"].feature_importances_
    label_map = {
        "avg cost (two people)": "Avg Cost (2 Orang)",
        "num of ratings": "Jumlah Ulasan (Num of Ratings)",
        "online_order": "Online Order (Ya/Tidak)",
        "table booking": "Table Booking (Ya/Tidak)",
    }
    labels = [label_map.get(f, f) for f in FEATURE_COLS]
    idx_sorted = np.argsort(importances)

    fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=200)
    bars = ax.barh([labels[i] for i in idx_sorted], importances[idx_sorted] * 100, color="#0D9488", height=0.55)
    ax.set_title("Kontribusi Fitur terhadap Estimasi Rating (Random Forest)", fontsize=11, fontweight="bold", pad=10)
    ax.set_xlabel("Kontribusi Relatif (%)", fontsize=10)
    ax.set_xlim(0, max(importances * 100) * 1.18)
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    for bar in bars:
        width = bar.get_width()
        ax.text(width + 1.0, bar.get_y() + bar.get_height() / 2, f"{width:.1f}%", va="center", fontsize=9, fontweight="bold")
    plt.tight_layout()
    plt.savefig(ARTIFACTS_DIR / "feature_importance.png")
    plt.close(fig)

    # 3. Grafik Perbandingan 2 Model (MAE, RMSE, R2)
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.8), dpi=200)
    metrics_cfg = [
        ("mae", "MAE (Lebih Kecil = Baik)", "#2563EB"),
        ("rmse", "RMSE (Lebih Kecil = Baik)", "#0D9488"),
        ("r2", "R2 Score (Lebih Besar = Baik)", "#D97706"),
    ]
    models = comparison_df["model"].tolist()

    for ax, (col, title, color) in zip(axes, metrics_cfg):
        vals = comparison_df[col].tolist()
        bars = ax.bar(models, vals, color=color, width=0.52)
        ax.set_title(title, fontsize=9.5, fontweight="bold", pad=8)
        ax.set_ylim(0, max(vals) * 1.25 if max(vals) > 0 else 1.0)
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        ax.tick_params(axis="x", labelsize=8.5)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + (max(vals) * 0.03), f"{h:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    plt.tight_layout()
    plt.savefig(ARTIFACTS_DIR / "model_comparison.png")
    plt.close(fig)

    print("Grafik tersimpan di artifacts/: actual_vs_predicted.png, feature_importance.png, model_comparison.png")


def main() -> None:
    if not DATASET_FILE.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan di {DATASET_FILE}. "
            "Unduh file CSV Zomato dari Kaggle lalu simpan dengan nama tersebut."
        )

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_and_clean_raw(DATASET_FILE)

    X = df[FEATURE_COLS]
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    print(f"Data Latih: {len(X_train)} baris | Data Uji: {len(X_test)} baris")

    # 1. Model Utama: Random Forest Regressor + GridSearchCV
    rf_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("regressor", RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1)),
        ]
    )
    rf_param_grid = {
        "regressor__n_estimators": [100, 200],
        "regressor__max_depth": [None, 10, 20],
        "regressor__min_samples_split": [2, 5],
    }
    rf_search = GridSearchCV(
        estimator=rf_pipeline,
        param_grid=rf_param_grid,
        cv=5,
        scoring="neg_mean_absolute_error",
        n_jobs=-1,
    )
    rf_search.fit(X_train, y_train)
    best_rf = rf_search.best_estimator_
    y_pred_rf = best_rf.predict(X_test)
    rf_metrics = evaluate_predictions(y_test, y_pred_rf)

    # 2. Model Pembanding: HistGradientBoostingRegressor + GridSearchCV
    hgb_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("regressor", HistGradientBoostingRegressor(random_state=RANDOM_STATE)),
        ]
    )
    hgb_param_grid = {
        "regressor__max_iter": [100, 200],
        "regressor__max_depth": [6, 10, None],
        "regressor__learning_rate": [0.05, 0.1],
    }
    hgb_search = GridSearchCV(
        estimator=hgb_pipeline,
        param_grid=hgb_param_grid,
        cv=5,
        scoring="neg_mean_absolute_error",
        n_jobs=-1,
    )
    hgb_search.fit(X_train, y_train)
    best_hgb = hgb_search.best_estimator_
    y_pred_hgb = best_hgb.predict(X_test)
    hgb_metrics = evaluate_predictions(y_test, y_pred_hgb)

    comparison_df = pd.DataFrame(
        [
            {"model": "Random Forest\n(Utama)", **rf_metrics, "cv_mae": round(float(-rf_search.best_score_), 4)},
            {"model": "HistGradientBoosting\n(Pembanding)", **hgb_metrics, "cv_mae": round(float(-hgb_search.best_score_), 4)},
        ]
    )

    print("\n=== PERBANDINGAN 2 MODEL PADA DATA UJI ===")
    print(comparison_df.to_string(index=False))

    # 3 contoh prediksi dari model utama (Random Forest)
    eval_df = X_test.copy()
    eval_df["actual_rating"] = y_test.values
    eval_df["predicted_rating"] = np.round(y_pred_rf, 3)
    eval_df["abs_error"] = np.round(np.abs(eval_df["actual_rating"] - eval_df["predicted_rating"]), 3)
    eval_sorted = eval_df.sort_values("abs_error").reset_index(drop=True)

    mid_idx = len(eval_sorted) // 2
    samples = pd.concat(
        [
            eval_sorted.iloc[[0]],
            eval_sorted.iloc[[mid_idx]],
            eval_sorted.iloc[[-1]],
        ],
        ignore_index=True,
    )

    print("\n=== 3 CONTOH PREDIKSI (MODEL UTAMA) ===")
    print(samples.to_string(index=False))

    metrics_payload = {
        "random_state": RANDOM_STATE,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "primary_model": {
            "name": "RandomForestRegressor",
            "best_params": rf_search.best_params_,
            "cv_mae": round(float(-rf_search.best_score_), 4),
            **rf_metrics,
        },
        "comparison_model": {
            "name": "HistGradientBoostingRegressor",
            "best_params": hgb_search.best_params_,
            "cv_mae": round(float(-hgb_search.best_score_), 4),
            **hgb_metrics,
        },
    }

    joblib.dump(best_rf, PIPELINE_PATH)
    samples.to_csv(SAMPLES_PATH, index=False)
    comparison_df.to_csv(ARTIFACTS_DIR / "model_comparison.csv", index=False)
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    save_evaluation_charts(y_test, y_pred_rf, best_rf, comparison_df)
    print(f"\nPipeline utama tersimpan di: {PIPELINE_PATH}")


if __name__ == "__main__":
    main()
