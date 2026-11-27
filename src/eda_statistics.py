"""
Motor de Estadística Exploratoria (EDA), Inferencia No Paramétrica y Diagnósticos
Multivariantes para el Fraud Feature Store (`src/eda_statistics.py`).

Implementa el rigor estadístico canónico de Odysseus (`AGENTS.md` / `.agents/rules/statistics.md`):
1. Estadísticos Robustos No Paramétricos (Mediana, IQR, Q25, Q75, Q95, MAD) vs.
   Paramétricos (Media, SD), junto con Skewness y Kurtosis por clase (Legítima vs. Fraude).
2. Contrastes Inferenciales de Separación Distributiva:
   - Prueba U de Mann-Whitney (p-valor no paramétrico de diferencia de medianas).
   - Prueba de Kolmogorov-Smirnov (D_KS) y Distancia de Wasserstein (W_1).
3. Diagnósticos Multivariantes:
   - Distancia de Mahalanobis (D_M^2 ~ chi^2_p, umbral alpha = 0.001 para outliers).
   - Factor de Inflación de la Varianza (VIF_j = 1 / (1 - R_j^2)).
   - Matriz de Correlación por Rangos de Spearman (rho_S).
4. Datos estructurados listos para visualización interactiva (Boxplots cuantílicos,
   Histogramas por clase, Heatmap de Spearman y Scatter Bivariado).

Author: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from scipy import stats

from feature_repo.features import (
    TRAINING_LABELS_PARQUET,
    USER_TRANSACTIONS_PARQUET,
)
from src.feature_store.store_engine import FeatureStore
from src.train import (
    ARTIFACTS_DIR,
    FEAST_FEATURES,
    MODEL_FEATURE_COLS,
    REPO_PATH,
    add_derived_ratios,
    train_and_materialize_pipeline,
)

EDA_REPORT_PATH = ARTIFACTS_DIR / "eda_statistics_report.json"


def _compute_vif(df_numeric: pd.DataFrame) -> Dict[str, float]:
    """
    Compute Variance Inflation Factor: VIF_j = 1 / (1 - R_j^2)
    via inverse correlation matrix diagonal (numerical stability).
    """
    X = df_numeric.to_numpy(dtype=float)
    corr = np.corrcoef(X, rowvar=False)
    try:
        inv_corr = np.linalg.pinv(corr)
        vifs = np.diag(inv_corr)
    except np.linalg.LinAlgError:
        vifs = np.ones(X.shape[1])
    return {
        col: round(float(max(1.0, v)), 3)
        for col, v in zip(df_numeric.columns, vifs)
    }


def _compute_mahalanobis_outliers(
    df_numeric: pd.DataFrame, alpha: float = 0.001
) -> Dict[str, Any]:
    """
    Compute squared Mahalanobis distance:
        D_M^2(x) = (x - mu)^T Sigma^{-1} (x - mu) ~ chi^2(p)
    Flags multivariate outliers exceeding chi^2_{1 - alpha}(p).
    """
    X = df_numeric.to_numpy(dtype=float)
    mu = np.mean(X, axis=0)
    cov = np.cov(X, rowvar=False)
    inv_cov = np.linalg.pinv(cov)
    diff = X - mu
    d2 = np.einsum("ij,jk,ik->i", diff, inv_cov, diff)

    p_dim = X.shape[1]
    threshold_chi2 = float(stats.chi2.ppf(1.0 - alpha, df=p_dim))
    outlier_mask = d2 > threshold_chi2

    return {
        "degrees_of_freedom_p": p_dim,
        "alpha_level": alpha,
        "chi2_critical_threshold": round(threshold_chi2, 3),
        "total_multivariate_outliers": int(np.sum(outlier_mask)),
        "outlier_percentage": round(float(np.mean(outlier_mask) * 100.0), 2),
        "median_mahalanobis_d2": round(float(np.median(d2)), 3),
        "max_mahalanobis_d2": round(float(np.max(d2)), 3),
        "d2_values": d2,
    }


def compute_comprehensive_eda_statistics(
    save_json: bool = True,
) -> Dict[str, Any]:
    """
    Loads the Point-in-Time joined dataset from the Offline Feature Store and
    computes univariate, bivariate (Legitimate vs. Fraud), and multivariate
    statistical diagnostics and visualization payloads.
    """
    if not USER_TRANSACTIONS_PARQUET.exists() or not TRAINING_LABELS_PARQUET.exists():
        train_and_materialize_pipeline()

    store = FeatureStore(repo_path=REPO_PATH)
    entity_df = pd.read_parquet(TRAINING_LABELS_PARQUET)
    df = store.get_historical_features(
        entity_df=entity_df,
        features=FEAST_FEATURES,
        principal_role="ml_trainer",
    ).to_df()
    df = add_derived_ratios(df)

    legit_df = df[df["is_fraud"] == 0]
    fraud_df = df[df["is_fraud"] == 1]

    feature_summary: List[Dict[str, Any]] = []
    boxplot_payload: Dict[str, Dict[str, Any]] = {}

    for col in MODEL_FEATURE_COLS:
        s_all = df[col].dropna().to_numpy(dtype=float)
        s_leg = legit_df[col].dropna().to_numpy(dtype=float)
        s_frd = fraud_df[col].dropna().to_numpy(dtype=float)

        # Inferential two-sample tests (Legitimate vs Fraud)
        ks_stat, ks_pval = stats.ks_2samp(s_leg, s_frd)
        mw_stat, mw_pval = stats.mannwhitneyu(s_frd, s_leg, alternative="two-sided")
        w1_dist = stats.wasserstein_distance(s_leg, s_frd)

        q25_all, q50_all, q75_all, q95_all = np.percentile(s_all, [25, 50, 75, 95])
        q25_leg, q50_leg, q75_leg = np.percentile(s_leg, [25, 50, 75])
        q25_frd, q50_frd, q75_frd = np.percentile(s_frd, [25, 50, 75])

        mad_all = float(np.median(np.abs(s_all - q50_all)))

        feature_summary.append(
            {
                "feature": col,
                "global_median": round(float(q50_all), 3),
                "global_iqr": round(float(q75_all - q25_all), 3),
                "global_mad": round(mad_all, 3),
                "global_mean": round(float(np.mean(s_all)), 3),
                "global_std": round(float(np.std(s_all)), 3),
                "global_q95": round(float(q95_all), 3),
                "skewness": round(float(stats.skew(s_all)), 3),
                "kurtosis": round(float(stats.kurtosis(s_all)), 3),
                "legit_median": round(float(q50_leg), 3),
                "legit_iqr": round(float(q75_leg - q25_leg), 3),
                "fraud_median": round(float(q50_frd), 3),
                "fraud_iqr": round(float(q75_frd - q25_frd), 3),
                "median_ratio_fraud_vs_legit": round(
                    float(q50_frd / max(1e-6, q50_leg)), 2
                ),
                "ks_statistic": round(float(ks_stat), 4),
                "ks_pvalue": float(f"{ks_pval:.2e}"),
                "mann_whitney_pvalue": float(f"{mw_pval:.2e}"),
                "wasserstein_w1": round(float(w1_dist), 3),
            }
        )

        # Quantile summary + 250 subsampled points per class for interactive box/violin plots
        rng = np.random.default_rng(42)
        leg_sample = rng.choice(
            s_leg, size=min(250, len(s_leg)), replace=False
        ).round(2).tolist()
        frd_sample = rng.choice(
            s_frd, size=min(250, len(s_frd)), replace=False
        ).round(2).tolist()
        boxplot_payload[col] = {
            "legit_sample": leg_sample,
            "fraud_sample": frd_sample,
            "legit_quantiles": [round(float(x), 2) for x in [q25_leg, q50_leg, q75_leg]],
            "fraud_quantiles": [round(float(x), 2) for x in [q25_frd, q50_frd, q75_frd]],
        }

    # Multivariate Diagnostics: VIF, Spearman Rank Correlation, and Mahalanobis
    numeric_df = df[MODEL_FEATURE_COLS].fillna(0.0)
    vif_map = _compute_vif(numeric_df)
    maha_info = _compute_mahalanobis_outliers(numeric_df, alpha=0.001)

    df_with_maha = df.copy()
    df_with_maha["mahalanobis_d2"] = maha_info["d2_values"]
    maha_legit_med = round(
        float(df_with_maha[df_with_maha["is_fraud"] == 0]["mahalanobis_d2"].median()), 3
    )
    maha_fraud_med = round(
        float(df_with_maha[df_with_maha["is_fraud"] == 1]["mahalanobis_d2"].median()), 3
    )

    spearman_corr = numeric_df.corr(method="spearman").round(3)
    spearman_matrix = {
        "columns": MODEL_FEATURE_COLS,
        "z": spearman_corr.values.tolist(),
    }

    # Attach VIF to each feature summary row
    for item in feature_summary:
        item["vif"] = vif_map.get(item["feature"], 1.0)

    # Bivariate scatter sample (tx_count_24h vs current_amount colored by class)
    rng = np.random.default_rng(101)
    leg_idx = rng.choice(legit_df.index, size=min(220, len(legit_df)), replace=False)
    frd_idx = rng.choice(fraud_df.index, size=min(180, len(fraud_df)), replace=False)

    scatter_payload = {
        "legit_tx_24h": legit_df.loc[leg_idx, "tx_count_24h"].astype(int).tolist(),
        "legit_amount": legit_df.loc[leg_idx, "current_amount"].round(2).tolist(),
        "legit_ratio_max": legit_df.loc[leg_idx, "amount_to_max_30d_ratio"].round(2).tolist(),
        "fraud_tx_24h": fraud_df.loc[frd_idx, "tx_count_24h"].astype(int).tolist(),
        "fraud_amount": fraud_df.loc[frd_idx, "current_amount"].round(2).tolist(),
        "fraud_ratio_max": fraud_df.loc[frd_idx, "amount_to_max_30d_ratio"].round(2).tolist(),
    }

    report_payload: Dict[str, Any] = {
        "dataset_overview": {
            "total_transactions": len(df),
            "legitimate_count": len(legit_df),
            "fraud_count": len(fraud_df),
            "fraud_prevalence_percent": round(float(df["is_fraud"].mean() * 100.0), 2),
            "unique_users": int(df["user_id"].nunique()),
        },
        "feature_statistical_table": feature_summary,
        "multivariate_diagnostics": {
            "vif_by_feature": vif_map,
            "mahalanobis_summary": {
                k: v for k, v in maha_info.items() if k != "d2_values"
            },
            "mahalanobis_median_legit": maha_legit_med,
            "mahalanobis_median_fraud": maha_fraud_med,
        },
        "visualizations": {
            "spearman_correlation_heatmap": spearman_matrix,
            "boxplots_by_class": boxplot_payload,
            "bivariate_scatter_sample": scatter_payload,
        },
    }

    if save_json:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        with open(EDA_REPORT_PATH, "w", encoding="utf-8") as f:
            json.dump(report_payload, f, indent=2)

    return report_payload


if __name__ == "__main__":
    rep = compute_comprehensive_eda_statistics()
    print("=" * 78)
    print("ODYSSEUS FRAUD FEATURE STORE - EDA & MULTIVARIATE STATISTICS REPORT")
    print("=" * 78)
    print("  - Overview:", rep["dataset_overview"])
    print(
        "  - Mahalanobis D^2 (Legit Median vs Fraud Median):",
        rep["multivariate_diagnostics"]["mahalanobis_median_legit"],
        "vs",
        rep["multivariate_diagnostics"]["mahalanobis_median_fraud"],
    )
    for row in rep["feature_statistical_table"]:
        print(
            f"  - {row['feature']:24s} | Legit Med={row['legit_median']:7.2f} (IQR={row['legit_iqr']:6.2f}) "
            f"| Fraud Med={row['fraud_median']:7.2f} (IQR={row['fraud_iqr']:6.2f}) "
            f"| KS={row['ks_statistic']:.3f} | VIF={row['vif']:.2f}"
        )
    print("=" * 78)
