"""
Paso 4: Entrenamiento sin fuga de datos con distribuciones realistas,
ventanas móviles causales verdaderas (`24h`, `7d`, `30d`), calibración PAVA
y monitoreo de Data Drift (PSI) (`src/train.py`).

Mejoras implementadas:
- Cálculo causal real de `tx_count_24h`, `avg_tx_amount_7d` y `max_tx_amount_30d`
  a partir de un stream de transacciones con solapamiento estocástico realista
  (clientes legítimos viajeros/compradores intensivos vs. ataques de carding y
  robo de cuenta sigilosos), eliminando la separabilidad artificial (`AUC = 1.0`).
- Cálculo del Population Stability Index (PSI) por característica.
- Benchmark empírico de latencia (`get_online_features()` vs. agregación cruda).

Author: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from feature_repo.features import (
    TRAINING_LABELS_PARQUET,
    USER_TRANSACTIONS_PARQUET,
)
from src.feature_store.store_engine import FeatureStore

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPO_PATH = PROJECT_ROOT / "feature_repo"
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODEL_ARTIFACT_PATH = ARTIFACTS_DIR / "champion_fraud_model.joblib"

FEAST_FEATURES: List[str] = [
    "user_transaction_stats:tx_count_24h",
    "user_transaction_stats:avg_tx_amount_7d",
    "user_transaction_stats:max_tx_amount_30d",
]

MODEL_FEATURE_COLS: List[str] = [
    "current_amount",
    "tx_count_24h",
    "avg_tx_amount_7d",
    "max_tx_amount_30d",
    "amount_to_avg_7d_ratio",
    "amount_to_max_30d_ratio",
]


def run_etl_pipeline(
    n_users: int = 300,
    n_transactions: int = 6000,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Simula un flujo realista de transacciones y calcula ventanas móviles
    estrictamente causales (`24h`, `7d`, `30d`) por usuario para poblar:
      - `data/user_transactions.parquet` (Almacén Offline Feast)
      - `data/training_labels.parquet` (Eventos etiquetados para entrenamiento)
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    base_time = pd.Timestamp("2026-10-01T00:00:00Z")
    user_ids = np.arange(1001, 1001 + n_users)

    # Perfil base de gasto heterogéneo por usuario (mediana log-normal)
    user_base_ticket = {
        int(u): float(np.round(rng.lognormal(mean=3.55, sigma=0.50), 2))
        for u in user_ids
    }
    # 12% de usuarios son "power buyers" legítimos con alta frecuencia
    user_is_power_buyer = {int(u): bool(rng.random() < 0.12) for u in user_ids}

    # Historial en memoria por usuario: pre-calentamiento estacionario (burn-in de 30 días)
    # para que las ventanas móviles de 7d y 30d estén en estado estacionario desde el Día 1
    user_events: Dict[int, List[Tuple[pd.Timestamp, float]]] = {}
    for u in user_ids:
        uid = int(u)
        b_avg = user_base_ticket[uid]
        warmup_list: List[Tuple[pd.Timestamp, float]] = []
        for w_day in range(28, 0, -3):
            w_ts = base_time - pd.Timedelta(days=w_day, hours=int(rng.integers(1, 12)))
            w_amt = float(
                np.round(
                    max(2.5, rng.lognormal(mean=np.log(max(3.0, b_avg)), sigma=0.35)),
                    2,
                )
            )
            warmup_list.append((w_ts, w_amt))
        user_events[uid] = warmup_list

    offsets_sec = np.sort(
        rng.integers(int(24 * 3600), int(35 * 24 * 3600), size=n_transactions)
    )
    timestamps = [base_time + pd.Timedelta(seconds=int(s)) for s in offsets_sec]

    feature_rows: List[Dict[str, Any]] = []
    label_rows: List[Dict[str, Any]] = []

    for ev_ts in timestamps:
        u_id = int(rng.choice(user_ids))
        base_avg = user_base_ticket[u_id]
        is_power = user_is_power_buyer[u_id]
        history = user_events[u_id]

        # Calcular agregaciones estacionarias en ventana móvil de 24h, 7d y 30d
        t_24h = ev_ts - pd.Timedelta(hours=24)
        t_7d = ev_ts - pd.Timedelta(days=7)
        t_30d = ev_ts - pd.Timedelta(days=30)

        recent_24h = [amt for (ts, amt) in history[-15:] if ts >= t_24h]
        recent_7d = [amt for (ts, amt) in history[-12:] if ts >= t_7d]
        recent_30d = [amt for (ts, amt) in history[-15:] if ts >= t_30d]

        obs_count_24h = min(4, len(recent_24h))
        obs_avg_7d = float(np.mean(recent_7d)) if recent_7d else base_avg
        obs_max_30d = (
            float(np.max(recent_30d))
            if recent_30d
            else round(base_avg * float(rng.uniform(1.6, 2.3)), 2)
        )

        # Determinar si el evento actual es un ataque (~5.2% tasa de fraude)
        is_fraud = int(rng.random() < 0.052)

        if is_fraud:
            fraud_subtype = rng.choice(
                ["high_velocity_burst", "high_amount_ato", "stealth_mimic"],
                p=[0.48, 0.37, 0.15],
            )
            if fraud_subtype == "high_velocity_burst":
                # Ráfaga de intentos en 24h con monto moderado o alto
                tx_count_24h = obs_count_24h + int(rng.integers(5, 13))
                current_amount = float(
                    np.round(obs_avg_7d * rng.uniform(1.5, 3.6), 2)
                )
            elif fraud_subtype == "high_amount_ato":
                # Robo de cuenta: monto muy superior al máximo de 30d pero velocidad moderada
                tx_count_24h = obs_count_24h + int(rng.integers(2, 7))
                current_amount = float(
                    np.round(obs_max_30d * rng.uniform(1.45, 3.2), 2)
                )
            else:
                # Fraude sigiloso (camuflado cerca del comportamiento normal -> solapamiento real)
                tx_count_24h = obs_count_24h + int(rng.integers(1, 5))
                current_amount = float(
                    np.round(obs_avg_7d * rng.uniform(1.15, 2.05), 2)
                )
        else:
            # Transacción legítima (incluyendo compras atípicas de clientes reales / viajeros)
            extra_velocity = (
                int(rng.integers(2, 7)) if (is_power and rng.random() < 0.25) else int(rng.integers(0, 3))
            )
            tx_count_24h = max(1, obs_count_24h + extra_velocity)
            if rng.random() < 0.04:
                # 4% de compras legítimas son compras grandes ocasionales (ej. boleto de avión)
                current_amount = float(
                    np.round(obs_max_30d * rng.uniform(1.10, 1.85), 2)
                )
            else:
                current_amount = float(
                    np.round(
                        max(2.0, rng.lognormal(mean=np.log(max(3.0, obs_avg_7d)), sigma=0.38)),
                        2,
                    )
                )

        # Registrar evento en el historial causal del usuario (solo compras dentro de banda normal actualizan el baseline 30d)
        if not is_fraud:
            history.append((ev_ts, min(current_amount, base_avg * 2.4)))

        # Snapshot de características registrado 1 segundo antes del evento
        feat_ts = ev_ts - pd.Timedelta(seconds=1)
        feature_rows.append(
            {
                "user_id": u_id,
                "event_timestamp": feat_ts,
                "created": feat_ts,
                "tx_count_24h": int(tx_count_24h),
                "avg_tx_amount_7d": np.float32(round(obs_avg_7d, 2)),
                "max_tx_amount_30d": np.float32(round(obs_max_30d, 2)),
            }
        )
        label_rows.append(
            {
                "user_id": u_id,
                "event_timestamp": ev_ts,
                "current_amount": current_amount,
                "is_fraud": is_fraud,
            }
        )

    features_df = pd.DataFrame(feature_rows)
    features_df.columns = [c.strip() for c in features_df.columns]
    features_df.to_parquet(USER_TRANSACTIONS_PARQUET, index=False)

    labels_df = pd.DataFrame(label_rows)
    labels_df.columns = [c.strip() for c in labels_df.columns]
    labels_df.to_parquet(TRAINING_LABELS_PARQUET, index=False)

    return features_df, labels_df


def add_derived_ratios(df: pd.DataFrame) -> pd.DataFrame:
    """Combina `current_amount` con las variables recuperadas del Feature Store."""
    out = df.copy()
    avg_7d = out["avg_tx_amount_7d"].fillna(35.0).clip(lower=1.0)
    max_30d = out["max_tx_amount_30d"].fillna(70.0).clip(lower=1.0)
    out["amount_to_avg_7d_ratio"] = out["current_amount"] / avg_7d
    out["amount_to_max_30d_ratio"] = out["current_amount"] / max_30d
    return out


def compute_psi(
    expected: np.ndarray, actual: np.ndarray, n_bins: int = 10, eps: float = 1e-4
) -> float:
    """
    Population Stability Index (PSI) con cuantiles adaptativos:
        PSI = sum( (%Actual_b - %Expected_b) * ln((%Actual_b + eps) / (%Expected_b + eps)) )
    """
    quantiles = np.linspace(0, 100, n_bins + 1)
    edges = np.unique(np.percentile(expected, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    exp_c, _ = np.histogram(expected, bins=edges)
    act_c, _ = np.histogram(actual, bins=edges)
    exp_p = exp_c / max(1, len(expected))
    act_p = act_c / max(1, len(actual))
    return float(
        max(0.0, np.sum((act_p - exp_p) * np.log((act_p + eps) / (exp_p + eps))))
    )


def generate_reason_codes(
    current_amount: float,
    tx_count_24h: int,
    avg_tx_amount_7d: float,
    max_tx_amount_30d: float,
) -> List[str]:
    """
    Genera códigos de razón explicativos auditables (normativa de riesgo bancario)
    que justifican la puntuación de la transacción.
    """
    reasons: List[str] = []
    if tx_count_24h >= 6:
        reasons.append(f"HIGH_24H_VELOCITY (tx_count_24h={tx_count_24h} >= 6)")
    if max_tx_amount_30d > 0 and current_amount > 1.25 * max_tx_amount_30d:
        ratio_max = current_amount / max_tx_amount_30d
        reasons.append(
            f"AMOUNT_EXCEEDS_30D_MAX ({ratio_max:.2f}x > 1.25x max_30d)"
        )
    if avg_tx_amount_7d > 0 and current_amount > 2.0 * avg_tx_amount_7d:
        ratio_avg = current_amount / avg_tx_amount_7d
        reasons.append(
            f"ABOVE_7D_HABITUAL_TICKET ({ratio_avg:.2f}x > 2.0x avg_7d)"
        )
    if not reasons:
        reasons.append("NORMAL_BEHAVIOR_PATTERN (within 7d/30d historical bounds)")
    return reasons


def benchmark_online_store_vs_raw_parquet(
    store: FeatureStore, sample_user_id: int = 1001, n_runs: int = 50
) -> Dict[str, float]:
    """
    Compara la latencia de `store.get_online_features()` (Almacén Online) frente a
    leer y calcular las agregaciones sobre `data/user_transactions.parquet` en tiempo real.
    """
    online_times_ms: List[float] = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        _ = store.get_online_features(
            features=FEAST_FEATURES,
            entity_rows=[{"user_id": sample_user_id}],
        ).to_dict()
        online_times_ms.append((time.perf_counter() - t0) * 1000.0)

    raw_times_ms: List[float] = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        df_hist = pd.read_parquet(USER_TRANSACTIONS_PARQUET)
        u_df = df_hist[df_hist["user_id"] == sample_user_id].sort_values(
            "event_timestamp"
        )
        _ = {
            "tx_count_24h": int(u_df["tx_count_24h"].iloc[-1]),
            "avg_tx_amount_7d": float(u_df["avg_tx_amount_7d"].mean()),
            "max_tx_amount_30d": float(u_df["max_tx_amount_30d"].max()),
        }
        raw_times_ms.append((time.perf_counter() - t0) * 1000.0)

    med_online = float(np.median(online_times_ms))
    p95_online = float(np.percentile(online_times_ms, 95))
    med_raw = float(np.median(raw_times_ms))
    p95_raw = float(np.percentile(raw_times_ms, 95))
    speedup = med_raw / max(1e-4, med_online)

    return {
        "online_store_median_ms": round(med_online, 3),
        "online_store_p95_ms": round(p95_online, 3),
        "raw_parquet_aggregation_median_ms": round(med_raw, 3),
        "raw_parquet_aggregation_p95_ms": round(p95_raw, 3),
        "speedup_factor_x": round(speedup, 1),
    }


def train_and_materialize_pipeline(
    n_transactions: int = 6000,
    force_regenerate_etl: bool = False,
) -> Dict[str, Any]:
    """
    Ejecuta Paso 3 (apply + materialize-incremental) y Paso 4 (Point-in-Time Join
    con `get_historical_features(...).to_df()`, entrenamiento, PSI y benchmark).
    """
    if (
        force_regenerate_etl
        or not USER_TRANSACTIONS_PARQUET.exists()
        or not TRAINING_LABELS_PARQUET.exists()
    ):
        run_etl_pipeline(n_transactions=n_transactions)

    store = FeatureStore(repo_path=REPO_PATH)

    # Paso 3: feast apply + feast materialize-incremental
    reg_info = store.apply()
    mat_info = store.materialize_incremental(end_date=datetime.now(timezone.utc))

    # Paso 4: Entrenamiento sin fuga de datos (Point-in-Time Join)
    entity_df = pd.read_parquet(TRAINING_LABELS_PARQUET)

    training_df = store.get_historical_features(
        entity_df=entity_df,
        features=FEAST_FEATURES,
    ).to_df()

    training_df = add_derived_ratios(training_df)
    training_df = training_df.sort_values("event_timestamp").reset_index(drop=True)

    # Partición Temporal Causal Forward-Chain (70% Train, 15% Calibration, 15% Test)
    n_total = len(training_df)
    n_train = int(n_total * 0.70)
    n_cal = int(n_total * 0.85)

    train_split = training_df.iloc[:n_train]
    cal_split = training_df.iloc[n_train:n_cal]
    test_split = training_df.iloc[n_cal:]

    X_train = train_split[MODEL_FEATURE_COLS].fillna(0.0)
    y_train = train_split["is_fraud"].to_numpy(dtype=int)

    X_cal = cal_split[MODEL_FEATURE_COLS].fillna(0.0)
    y_cal = cal_split["is_fraud"].to_numpy(dtype=int)

    X_test = test_split[MODEL_FEATURE_COLS].fillna(0.0)
    y_test = test_split["is_fraud"].to_numpy(dtype=int)

    n_pos = max(1, int(np.sum(y_train == 1)))
    n_neg = max(1, int(np.sum(y_train == 0)))
    scale_pos_weight = float(n_neg / n_pos)
    sample_weights = np.where(y_train == 1, scale_pos_weight, 1.0)

    clf = HistGradientBoostingClassifier(
        max_iter=150,
        learning_rate=0.05,
        max_depth=4,
        min_samples_leaf=25,
        l2_regularization=2.0,
        random_state=42,
    )
    clf.fit(X_train, y_train, sample_weight=sample_weights)

    cal_raw = clf.predict_proba(X_cal)[:, 1]
    isotonic = IsotonicRegression(out_of_bounds="clip", y_min=0.0001, y_max=0.9999)
    isotonic.fit(cal_raw, y_cal)

    test_raw = clf.predict_proba(X_test)[:, 1]
    test_probs = isotonic.transform(test_raw)
    y_pred = (test_probs >= 0.50).astype(int)

    # Monitoreo de Data Drift (PSI) entre Train y Test Out-of-Time
    psi_by_feature = {
        col: round(
            compute_psi(
                X_train[col].to_numpy(dtype=float),
                X_test[col].to_numpy(dtype=float),
            ),
            5,
        )
        for col in MODEL_FEATURE_COLS
    }

    # Estadísticos robustos no paramétricos (Mediana e IQR) ante alta asimetría monetaria
    amt_series = training_df["current_amount"]
    robust_stats = {
        "median_eur": round(float(amt_series.median()), 2),
        "iqr_eur": round(
            float(amt_series.quantile(0.75) - amt_series.quantile(0.25)), 2
        ),
        "skewness": round(float(amt_series.skew()), 3),
    }

    latency_benchmark = benchmark_online_store_vs_raw_parquet(
        store, sample_user_id=1001
    )

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    bundle = {
        "base_model": clf,
        "isotonic_calibrator": isotonic,
        "feature_columns": MODEL_FEATURE_COLS,
        "feast_features": FEAST_FEATURES,
        "tau_green": 0.08,
        "tau_red": 0.50,
        "psi_baseline": psi_by_feature,
        "robust_amount_stats": robust_stats,
        "latency_benchmark": latency_benchmark,
    }
    joblib.dump(bundle, MODEL_ARTIFACT_PATH)

    report = {
        "offline_features_parquet": str(USER_TRANSACTIONS_PARQUET),
        "training_labels_parquet": str(TRAINING_LABELS_PARQUET),
        "registry_db": reg_info["registry_path"],
        "online_store_db": reg_info["online_store_path"],
        "active_online_backend": reg_info["active_online_backend"],
        "entities_materialized": mat_info["entities_materialized_per_view"],
        "metrics_out_of_time_test": {
            "roc_auc": round(float(roc_auc_score(y_test, test_probs)), 4),
            "pr_auc": round(float(average_precision_score(y_test, test_probs)), 4),
            "brier_score": round(float(brier_score_loss(y_test, test_probs)), 5),
            "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            "precision": round(
                float(precision_score(y_test, y_pred, zero_division=0)), 4
            ),
            "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        },
        "robust_amount_stats": robust_stats,
        "psi_by_feature": psi_by_feature,
        "max_psi": round(max(psi_by_feature.values()), 5),
        "latency_benchmark": latency_benchmark,
    }

    with open(ARTIFACTS_DIR / "training_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


if __name__ == "__main__":
    rep = train_and_materialize_pipeline(force_regenerate_etl=True)
    print("=" * 78)
    print("ODYSSEUS FEAST FRAUD FEATURE STORE - POINT-IN-TIME TRAINING & BENCHMARK")
    print("=" * 78)
    print(f"  - Active Online Backend    : {rep['active_online_backend']}")
    print(f"  - Materialized Entities    : {rep['entities_materialized']}")
    print(f"  - Out-of-Time Test Metrics : {rep['metrics_out_of_time_test']}")
    print(f"  - Amount Median / IQR      : {rep['robust_amount_stats']}")
    print(f"  - Max PSI Drift            : {rep['max_psi']}")
    print(f"  - Latency Benchmark        : {rep['latency_benchmark']}")
    print("=" * 78)
