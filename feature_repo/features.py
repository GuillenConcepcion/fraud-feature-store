"""
Paso 2: Definición de características, procedencia (Data Lineage) y políticas
de seguridad ACL (`feature_repo/features.py`).

Cumple los 3 pilares empresariales de un Feature Store:
1. Registro con búsqueda, metadatos, procedencia (lineage) y prevención de duplicados.
2. Procesamiento híbrido por lotes (Offline Parquet) y en línea (Online SQLite WAL / Redis).
3. Seguridad y Gobernanza con Listas de Control de Acceso (ACL) por rol y clasificación PII.

Author: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
USER_TRANSACTIONS_PARQUET = DATA_DIR / "user_transactions.parquet"
TRAINING_LABELS_PARQUET = DATA_DIR / "training_labels.parquet"

ENTITIES_SCHEMA: List[Dict[str, Any]] = [
    {
        "name": "user",
        "join_key": "user_id",
        "value_type": "INT64",
        "description": "Identificador único del cliente / tarjetahabiente.",
        "owner": "risk-data-engineering@odysseus.ai",
        "pii_classification": "PSEUDONYMIZED_ID",
    }
]

# Listas de Control de Acceso (ACL / RBAC) a nivel de FeatureView
ACL_POLICIES: Dict[str, Dict[str, List[str]]] = {
    "user_transaction_stats": {
        "READ_ONLINE": ["fraud_scoring_service", "ml_trainer", "risk_auditor", "admin"],
        "READ_OFFLINE": ["ml_trainer", "data_engineer", "risk_auditor", "admin"],
        "WRITE_PUSH": ["fraud_scoring_service", "data_engineer", "admin"],
        "MATERIALIZE": ["data_engineer", "ml_trainer", "admin"],
        "ADMIN_APPLY": ["data_engineer", "admin"],
    }
}

FEATURE_VIEWS_SCHEMA: List[Dict[str, Any]] = [
    {
        "name": "user_transaction_stats",
        "entities": ["user_id"],
        "ttl_seconds": int(timedelta(days=30).total_seconds()),
        "offline_source_path": str(USER_TRANSACTIONS_PARQUET),
        "relative_source_path": "../data/user_transactions.parquet",
        "timestamp_field": "event_timestamp",
        "created_timestamp_field": "created",
        "online": True,
        "owner": "guillenconcepcion@gmail.com",
        "domain": "financial_fraud_risk",
        "version": "1.1.0",
        "compliance_standard": "PCI-DSS / GDPR Art. 22 (Automated Decision Explainability)",
        "provenance": {
            "upstream_system": "Core Payment Gateway Stream (ISO-8583 / Kafka)",
            "etl_pipeline": "src/train.py::run_etl_pipeline",
            "offline_storage_format": "Apache Parquet (Snappy Columnar)",
            "online_storage_engine": "SQLite WAL / Redis 7.2 Key-Value Store",
            "refresh_sla": "Batch Incremental (Hourly) + Real-Time PushSource (< 1 ms)",
        },
        "acl_policy": ACL_POLICIES["user_transaction_stats"],
        "features": [
            {
                "name": "tx_count_24h",
                "dtype": "Int64",
                "description": "Número de transacciones del cliente en las últimas 24 horas (ventana móvil causal).",
                "tags": ["velocity", "carding_detection", "realtime_push"],
                "transformation_lineage": "COUNT(transaction_id) OVER (PARTITION BY user_id RANGE BETWEEN INTERVAL 24 HOUR PRECEDING AND 1 SECOND PRECEDING)",
                "pii_classification": "NON_PII_BEHAVIORAL",
            },
            {
                "name": "avg_tx_amount_7d",
                "dtype": "Float32",
                "description": "Monto promedio de transacciones del cliente en los últimos 7 días (EUR).",
                "tags": ["spend_profile", "habitual_ticket", "7d_window"],
                "transformation_lineage": "AVG(current_amount) OVER (PARTITION BY user_id RANGE BETWEEN INTERVAL 7 DAY PRECEDING AND 1 SECOND PRECEDING)",
                "pii_classification": "NON_PII_FINANCIAL_AGGREGATE",
            },
            {
                "name": "max_tx_amount_30d",
                "dtype": "Float32",
                "description": "Monto máximo de transacción del cliente en los últimos 30 días (EUR).",
                "tags": ["spend_ceiling", "account_takeover", "30d_window"],
                "transformation_lineage": "MAX(current_amount) OVER (PARTITION BY user_id RANGE BETWEEN INTERVAL 30 DAY PRECEDING AND 1 SECOND PRECEDING)",
                "pii_classification": "NON_PII_FINANCIAL_AGGREGATE",
            },
        ],
    }
]

FEATURE_SERVICE_NAME = "fraud_detection_service"

# Definición nativa de Feast para ejecución con `feast apply`
try:
    from feast import Entity, FeatureService, FeatureView, Field, FileSource
    from feast.types import Float32, Int64

    user = Entity(
        name="user",
        join_keys=["user_id"],
        description="Identificador único del cliente",
    )

    transaction_source = FileSource(
        name="user_transactions_source",
        path="../data/user_transactions.parquet",
        timestamp_field="event_timestamp",
        created_timestamp_column="created",
    )

    user_tx_features = FeatureView(
        name="user_transaction_stats",
        entities=[user],
        ttl=timedelta(days=30),
        schema=[
            Field(name="tx_count_24h", dtype=Int64),
            Field(name="avg_tx_amount_7d", dtype=Float32),
            Field(name="max_tx_amount_30d", dtype=Float32),
        ],
        online=True,
        source=transaction_source,
    )

    fraud_feature_service = FeatureService(
        name=FEATURE_SERVICE_NAME,
        features=[user_tx_features],
    )
except ImportError:
    pass
