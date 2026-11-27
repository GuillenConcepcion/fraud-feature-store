"""
Suite de Pruebas E2E para `fraud-feature-store` verificando los 3 Pilares Empresariales
y los 5 pasos de Feast:
1. Pilar 1 — Registro de características con búsqueda (`search_features`), metadatos,
   procedencia (`get_data_lineage`) y prevención de duplicados (`validate_feature_not_duplicated`).
2. Pilar 2 — Procesamiento por lotes (`get_historical_features` Point-in-Time Join) y
   servicio en línea de baja latencia (`get_online_features` < 10 ms + `push_online_features`).
3. Pilar 3 — Seguridad y Gobernanza: Listas de Control de Acceso (ACLs por rol),
   bloqueo de accesos no autorizados (`PermissionError` / `HTTP 403`) y registros de
   auditoría inmutables (`get_audit_logs`).

Author: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from feature_repo.features import (
    TRAINING_LABELS_PARQUET,
    USER_TRANSACTIONS_PARQUET,
)
from src.app import app
from src.feature_store.store_engine import FeatureStore
from src.train import (
    FEAST_FEATURES,
    REPO_PATH,
    benchmark_online_store_vs_raw_parquet,
    train_and_materialize_pipeline,
)


@pytest.fixture(scope="session")
def initialized_pipeline() -> dict:
    return train_and_materialize_pipeline(
        n_transactions=4000, force_regenerate_etl=True
    )


@pytest.fixture(scope="session")
def initialized_store(initialized_pipeline: dict) -> FeatureStore:
    return FeatureStore(repo_path=REPO_PATH)


def test_pilar1_searchable_registry_provenance_and_duplication_guard(
    initialized_store: FeatureStore,
) -> None:
    """
    Verifica el Pilar 1 (Registro de características):
    - Búsqueda por texto (`query`), etiqueta (`tag`) y propietario (`owner`).
    - Presencia de metadatos, fuente (`source_path`) y procedencia (`transformation_lineage`).
    - Prevención de duplicación de características por nombre o fórmula.
    """
    all_features = initialized_store.search_features()
    assert len(all_features) == 3

    velocity_matches = initialized_store.search_features(
        query="24 horas", tag="velocity"
    )
    assert len(velocity_matches) == 1
    feat = velocity_matches[0]
    assert feat["feature_fqn"] == "user_transaction_stats:tx_count_24h"
    assert "COUNT(transaction_id)" in feat["transformation_lineage"]
    assert "user_transactions.parquet" in feat["source_path"]

    # Detección de duplicados por nombre o fórmula idéntica
    dup_by_name = initialized_store.validate_feature_not_duplicated("tx_count_24h")
    assert dup_by_name["is_duplicate"] is True
    assert dup_by_name["reason"] == "EXACT_NAME_MATCH"

    dup_by_formula = initialized_store.validate_feature_not_duplicated(
        "new_velocity_alias",
        candidate_transformation=feat["transformation_lineage"],
    )
    assert dup_by_formula["is_duplicate"] is True
    assert dup_by_formula["reason"] == "IDENTICAL_TRANSFORMATION_LINEAGE"

    unique_check = initialized_store.validate_feature_not_duplicated(
        "merchant_cross_border_ratio_90d",
        candidate_transformation="AVG(is_international) OVER 90d",
    )
    assert unique_check["is_duplicate"] is False


def test_pilar2_batch_point_in_time_join_and_online_low_latency(
    initialized_pipeline: dict,
    initialized_store: FeatureStore,
) -> None:
    """
    Verifica el Pilar 2 (Procesamiento por lotes y en línea):
    - Batch Point-in-Time Join sin fuga del futuro y ROC-AUC realista.
    - Online serving en < 10 ms y actualización en streaming (`push_online_features`).
    """
    assert USER_TRANSACTIONS_PARQUET.exists()
    assert TRAINING_LABELS_PARQUET.exists()

    roc_auc = initialized_pipeline["metrics_out_of_time_test"]["roc_auc"]
    assert 0.85 <= roc_auc < 0.999

    df_tx = pd.read_parquet(USER_TRANSACTIONS_PARQUET).sort_values("event_timestamp")
    sample_user = int(df_tx["user_id"].iloc[0])
    user_rows = df_tx[df_tx["user_id"] == sample_user].reset_index(drop=True)

    t_probe = pd.Timestamp(user_rows.loc[0, "event_timestamp"]) + pd.Timedelta(milliseconds=500)
    expected_count = int(user_rows.loc[0, "tx_count_24h"])

    entity_probe = pd.DataFrame(
        [{"user_id": sample_user, "event_timestamp": t_probe, "is_fraud": 0}]
    )
    training_df = initialized_store.get_historical_features(
        entity_df=entity_probe,
        features=FEAST_FEATURES,
        principal_role="ml_trainer",
    ).to_df()
    assert int(training_df.loc[0, "tx_count_24h"]) == expected_count

    mat = initialized_store.materialize_incremental(end_date=datetime.now(timezone.utc))
    assert mat["status"] == "MATERIALIZED"

    push_res = initialized_store.push_online_features(
        feature_view_name="user_transaction_stats",
        entity_row={"user_id": 1005},
        feature_values={
            "tx_count_24h": 14,
            "avg_tx_amount_7d": 40.0,
            "max_tx_amount_30d": 95.0,
        },
        principal_role="fraud_scoring_service",
    )
    assert push_res["status"] == "PUSHED_TO_ONLINE_STORE"

    online_resp = initialized_store.get_online_features(
        features=FEAST_FEATURES,
        entity_rows=[{"user_id": 1005}],
        principal_role="fraud_scoring_service",
    )
    assert int(online_resp.to_dict()["tx_count_24h"][0]) == 14

    bench = benchmark_online_store_vs_raw_parquet(
        initialized_store, sample_user_id=1005, n_runs=20
    )
    assert bench["online_store_median_ms"] < 10.0


def test_pilar3_security_acl_audit_log_and_lineage_endpoints(
    initialized_store: FeatureStore,
) -> None:
    """
    Verifica el Pilar 3 (Seguridad y Gobernanza):
    - Bloqueo por ACL cuando un rol no autorizado (`unauthorized_guest`) intenta
      leer el almacén online o escribir vía push (`PermissionError` y HTTP 403).
    - Registro inmutable del intento denegado (`ACL_DENIED`) en `governance_audit_log`.
    - Endpoints FastAPI `/registry/search`, `/governance/lineage` y `/governance/audit-log`.
    """
    with pytest.raises(PermissionError, match="ACL Security Violation"):
        initialized_store.get_online_features(
            features=FEAST_FEATURES,
            entity_rows=[{"user_id": 1001}],
            principal_role="unauthorized_guest",
        )

    client = TestClient(app)

    # 1. Endpoint de búsqueda en el catálogo (/registry/search)
    search_r = client.get("/registry/search?q=promedio&tag=7d_window")
    assert search_r.status_code == 200
    assert search_r.json()["total_matches"] == 1
    assert search_r.json()["features"][0]["feature_name"] == "avg_tx_amount_7d"

    # 2. Endpoint de linaje y procedencia (/governance/lineage)
    lin_r = client.get("/governance/lineage")
    assert lin_r.status_code == 200
    assert (
        lin_r.json()["feature_views_lineage"][0]["provenance"]["upstream_system"]
        == "Core Payment Gateway Stream (ISO-8583 / Kafka)"
    )

    # 3. Rechazo HTTP 403 por ACL cuando un rol inválido invoca /predict
    denied_r = client.post(
        "/predict?user_id=1001&current_amount=90.0",
        headers={"X-Principal-Role": "external_anonymous"},
    )
    assert denied_r.status_code == 403

    # 4. Verificación del registro de auditoría (/governance/audit-log) por el rol risk_auditor
    audit_r = client.get(
        "/governance/audit-log?limit=15",
        headers={"X-Principal-Role": "risk_auditor"},
    )
    assert audit_r.status_code == 200
    audit_entries = audit_r.json()["audit_trail"]
    assert any(e["status"] == "ACL_DENIED" for e in audit_entries)
    assert any(e["status"] == "AUTHORIZED" for e in audit_entries)

    # 5. Verificación del Dashboard Ejecutivo HTML5 (/dashboard) y Estadística EDA (/statistics/eda)
    dash_r = client.get("/dashboard")
    assert dash_r.status_code == 200
    assert "Odysseus Fraud Feature Store" in dash_r.text
    assert "Simulador de Pasarela de Pago" in dash_r.text
    assert "Tabla Canónica de Estadística No Paramétrica" in dash_r.text

    eda_r = client.get("/statistics/eda")
    assert eda_r.status_code == 200
    eda_body = eda_r.json()
    assert len(eda_body["feature_statistical_table"]) == 6
    assert "mahalanobis_median_fraud" in eda_body["multivariate_diagnostics"]
    assert "spearman_correlation_heatmap" in eda_body["visualizations"]


def test_thread_safe_concurrent_reads_and_writes(
    initialized_store: FeatureStore,
) -> None:
    """Verifica que lecturas y escrituras concurrentes multi-hilo son thread-safe."""

    def worker_task(idx: int) -> int:
        uid = 1001 + (idx % 20)
        if idx % 5 == 0:
            initialized_store.push_online_features(
                feature_view_name="user_transaction_stats",
                entity_row={"user_id": uid},
                feature_values={
                    "tx_count_24h": idx,
                    "avg_tx_amount_7d": 45.0,
                    "max_tx_amount_30d": 110.0,
                },
            )
        res = initialized_store.get_online_features(
            features=FEAST_FEATURES,
            entity_rows=[{"user_id": uid}],
        ).to_dict()
        return len(res["tx_count_24h"])

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(worker_task, range(40)))
    assert all(r == 1 for r in results)
