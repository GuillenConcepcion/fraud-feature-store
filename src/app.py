"""
Paso 5: Inferencia en tiempo real y Gobernanza del Feature Store (`src/app.py`).

Cumple los 3 pilares empresariales:
1. Catálogo con Búsqueda, Metadatos y Procedencia (`GET /registry/search`, `GET /governance/lineage`).
2. Procesamiento por Lotes y Servicio en Línea de Baja Latencia (`POST /predict`, `POST /features/push`).
3. Seguridad y Gobernanza con Listas de Control de Acceso (ACL via header `X-Principal-Role`)
   y Registros de Auditoría Inmutables (`GET /governance/audit-log`).

Author: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""

from __future__ import annotations

import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import pandas as pd
from fastapi import Body, FastAPI, Header, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from src.dashboard import DASHBOARD_HTML_PATH, generate_standalone_html_dashboard
from src.eda_statistics import compute_comprehensive_eda_statistics
from src.feature_store.store_engine import FeatureStore
from src.train import (
    FEAST_FEATURES,
    MODEL_ARTIFACT_PATH,
    MODEL_FEATURE_COLS,
    REPO_PATH,
    add_derived_ratios,
    benchmark_online_store_vs_raw_parquet,
    generate_reason_codes,
    train_and_materialize_pipeline,
)

app = FastAPI(
    title="Odysseus Fraud Feature Store — Enterprise Governance & Real-Time Scoring",
    description=(
        "Feature Store Híbrido con Catálogo de Búsqueda, Linaje de Datos, "
        "Control de Acceso Basado en Roles (ACL), Registro de Auditoría e Inferencia < 1 ms."
    ),
    version="1.2.0",
)

store = FeatureStore(repo_path=REPO_PATH)
_MODEL_BUNDLE: Optional[Dict[str, Any]] = None


def _ensure_initialized() -> Dict[str, Any]:
    global _MODEL_BUNDLE
    if not MODEL_ARTIFACT_PATH.exists() or not store.online_db_path.exists():
        train_and_materialize_pipeline()
    if _MODEL_BUNDLE is None:
        _MODEL_BUNDLE = joblib.load(MODEL_ARTIFACT_PATH)
    return _MODEL_BUNDLE


class PredictPayload(BaseModel):
    """Cuerpo JSON opcional para `/predict`."""

    user_id: int = Field(..., ge=1, description="Identificador único del cliente.")
    current_amount: float = Field(..., gt=0.0, description="Monto actual de la transacción (EUR).")
    auto_push_velocity: bool = Field(
        default=False,
        description="Si es True, actualiza atómicamente tx_count_24h y max_tx_amount_30d en el Online Store.",
    )


class PushFeaturesPayload(BaseModel):
    """Payload para actualización en streaming del Almacén Online (`Feast PushSource`)."""

    user_id: int = Field(..., ge=1, description="ID del cliente (`user_id`).")
    tx_count_24h: int = Field(..., ge=0, description="Nuevo contador de transacciones en 24h.")
    avg_tx_amount_7d: float = Field(..., gt=0.0, description="Promedio actualizado de 7 días (EUR).")
    max_tx_amount_30d: float = Field(..., gt=0.0, description="Máximo actualizado de 30 días (EUR).")


@app.get("/health")
def health_check() -> Dict[str, Any]:
    bundle = _ensure_initialized()
    return {
        "status": "HEALTHY",
        "project": store.project,
        "provider": store.provider,
        "configured_online_store": store.online_type,
        "active_online_backend": store.active_online_backend,
        "model_loaded": bundle is not None,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/dashboard", response_class=HTMLResponse)
def serve_executive_dashboard() -> HTMLResponse:
    """
    Sirve el Cockpit Ejecutivo HTML5 Interactivo del Fraud Feature Store
    directamente en `http://localhost:8005/dashboard`.
    """
    _ensure_initialized()
    html_path = generate_standalone_html_dashboard(DASHBOARD_HTML_PATH)
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"), status_code=200)


# ==============================================================================
# PILAR 1: CATÁLOGO DE CARACTERÍSTICAS CON BÚSQUEDA, METADATOS Y PROCEDENCIA
# ==============================================================================
@app.get("/registry/search")
def search_feature_catalog(
    q: str = Query(default="", description="Texto a buscar en nombre, descripción, fórmula o dominio."),
    tag: Optional[str] = Query(default=None, description="Filtrar por etiqueta semántica (ej. velocity, 7d_window)."),
    owner: Optional[str] = Query(default=None, description="Filtrar por propietario de la característica."),
) -> Dict[str, Any]:
    """
    Catálogo con función de búsqueda: devuelve definiciones de características,
    metadatos, procedencia (fórmula SQL/Python) y fuentes para evitar duplicación
    y facilitar su reutilización.
    """
    _ensure_initialized()
    matches: List[Dict[str, Any]] = store.search_features(query=q, tag=tag, owner=owner)
    return {
        "query": q,
        "tag_filter": tag,
        "owner_filter": owner,
        "total_matches": len(matches),
        "features": matches,
    }


# ==============================================================================
# PILAR 3: SEGURIDAD, LINAJE DE ORIGEN Y REGISTROS DE AUDITORÍA (ACL / RBAC)
# ==============================================================================
@app.get("/governance/lineage")
def get_feature_provenance_and_lineage() -> Dict[str, Any]:
    """
    Devuelve la procedencia completa (Data Lineage), fuentes upstream, fórmulas de
    transformación, clasificación PII y listas de control de acceso (ACLs).
    """
    _ensure_initialized()
    return store.get_data_lineage()


@app.get("/governance/audit-log")
def get_compliance_audit_trail(
    limit: int = Query(default=50, ge=1, le=500),
    x_principal_role: str = Header(default="risk_auditor"),
) -> Dict[str, Any]:
    """
    Devuelve los registros inmutables de auditoría de uso y seguridad del Feature Store.
    """
    _ensure_initialized()
    if x_principal_role not in {"risk_auditor", "admin", "data_engineer"}:
        raise HTTPException(
            status_code=403,
            detail=f"ACL Denied: Role '{x_principal_role}' cannot read compliance audit logs.",
        )
    logs = store.get_audit_logs(limit=limit)
    return {"total_entries": len(logs), "audit_trail": logs}


@app.get("/monitoring/drift")
def get_psi_drift_report() -> Dict[str, Any]:
    """Monitoreo de Data Drift mediante Population Stability Index (PSI)."""
    bundle = _ensure_initialized()
    psi_map: Dict[str, float] = bundle.get("psi_baseline", {})
    max_psi = max(psi_map.values()) if psi_map else 0.0
    if max_psi < 0.10:
        status = "STABLE (PSI < 0.10)"
    elif max_psi < 0.25:
        status = "MODERATE_DRIFT (0.10 <= PSI < 0.25)"
    else:
        status = "CRITICAL_DRIFT_RETRAIN_TRIGGERED (PSI >= 0.25)"

    return {
        "drift_status": status,
        "max_psi": round(max_psi, 5),
        "psi_by_feature": psi_map,
        "robust_amount_stats": bundle.get("robust_amount_stats", {}),
    }


@app.get("/statistics/eda")
def get_eda_and_multivariate_statistics() -> Dict[str, Any]:
    """
    Devuelve el análisis estadístico completo de la data del Feature Store:
    Mediana, IQR, MAD, Skewness, Kurtosis, pruebas de Mann-Whitney U y
    Kolmogorov-Smirnov, Distancia de Wasserstein, VIF, Mahalanobis D^2 y
    matriz de correlación de Spearman.
    """
    _ensure_initialized()
    return compute_comprehensive_eda_statistics(save_json=True)


# ==============================================================================
# PILAR 2: SERVICIO EN LÍNEA DE BAJA LATENCIA Y STREAMING PUSH CON ACL
# ==============================================================================
@app.post("/features/push")
def push_realtime_features(
    payload: PushFeaturesPayload,
    x_principal_role: str = Header(default="fraud_scoring_service"),
) -> Dict[str, Any]:
    """
    Actualiza en tiempo real (< 1 ms) las características de un usuario en el
    Almacén Online validando permisos en la Lista de Control de Acceso (ACL).
    """
    _ensure_initialized()
    try:
        return store.push_online_features(
            feature_view_name="user_transaction_stats",
            entity_row={"user_id": payload.user_id},
            feature_values={
                "tx_count_24h": payload.tx_count_24h,
                "avg_tx_amount_7d": round(payload.avg_tx_amount_7d, 2),
                "max_tx_amount_30d": round(payload.max_tx_amount_30d, 2),
            },
            principal_role=x_principal_role,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc


@app.get("/benchmark/latency")
def run_latency_benchmark(user_id: int = 1001, n_runs: int = 30) -> Dict[str, Any]:
    _ensure_initialized()
    return benchmark_online_store_vs_raw_parquet(
        store=store, sample_user_id=user_id, n_runs=n_runs
    )


@app.post("/predict")
def predict_fraud(
    user_id: Optional[int] = Query(default=None, description="ID del cliente (`user_id`)."),
    current_amount: Optional[float] = Query(default=None, description="Monto actual de la transacción."),
    payload: Optional[PredictPayload] = Body(default=None),
    x_principal_role: str = Header(default="fraud_scoring_service"),
) -> Dict[str, Any]:
    """
    Paso 5: Inferencia en tiempo real consultando el Almacén Online de Feast
    con verificación de ACL (`X-Principal-Role`) y registro de auditoría.
    """
    t0 = time.perf_counter()
    bundle = _ensure_initialized()

    resolved_user_id = (
        user_id if user_id is not None else (payload.user_id if payload else 1001)
    )
    resolved_amount = (
        current_amount
        if current_amount is not None
        else (payload.current_amount if payload else 50.0)
    )
    auto_push = payload.auto_push_velocity if payload else False

    # 1. Consulta de baja latencia al almacén online con control de acceso ACL
    t_fetch_0 = time.perf_counter()
    try:
        online_resp = store.get_online_features(
            features=[
                "user_transaction_stats:tx_count_24h",
                "user_transaction_stats:avg_tx_amount_7d",
                "user_transaction_stats:max_tx_amount_30d",
            ],
            entity_rows=[{"user_id": resolved_user_id}],
            principal_role=x_principal_role,
            audit_log=True,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc

    feature_vector = online_resp.to_dict()
    freshness_sec = online_resp.freshness_seconds.get(f"user_id={resolved_user_id}")
    online_fetch_ms = (time.perf_counter() - t_fetch_0) * 1000.0

    tx_count_24h = (
        int(feature_vector["tx_count_24h"][0])
        if feature_vector.get("tx_count_24h")
        and feature_vector["tx_count_24h"][0] is not None
        else 1
    )
    avg_tx_amount_7d = (
        float(feature_vector["avg_tx_amount_7d"][0])
        if feature_vector.get("avg_tx_amount_7d")
        and feature_vector["avg_tx_amount_7d"][0] is not None
        else 35.0
    )
    max_tx_amount_30d = (
        float(feature_vector["max_tx_amount_30d"][0])
        if feature_vector.get("max_tx_amount_30d")
        and feature_vector["max_tx_amount_30d"][0] is not None
        else 75.0
    )

    # 2. Evaluación con el modelo @champion + Calibrador Isotónico PAVA
    t_inf_0 = time.perf_counter()
    input_df = add_derived_ratios(
        pd.DataFrame(
            [
                {
                    "current_amount": float(resolved_amount),
                    "tx_count_24h": tx_count_24h,
                    "avg_tx_amount_7d": avg_tx_amount_7d,
                    "max_tx_amount_30d": max_tx_amount_30d,
                }
            ]
        )
    )
    X_live = input_df[MODEL_FEATURE_COLS].fillna(0.0)

    raw_prob = float(bundle["base_model"].predict_proba(X_live)[:, 1][0])
    fraud_prob = float(bundle["isotonic_calibrator"].transform([raw_prob])[0])

    tau_green = float(bundle.get("tau_green", 0.08))
    tau_red = float(bundle.get("tau_red", 0.50))
    if fraud_prob < tau_green:
        triage_zone, decision = "ZONA_VERDE", "APROBACION_INSTANTANEA"
    elif fraud_prob < tau_red:
        triage_zone, decision = "ZONA_AMBAR", "DESAFIO_2FA"
    else:
        triage_zone, decision = "ZONA_ROJA", "BLOQUEO_FRAUDE"

    reason_codes = generate_reason_codes(
        current_amount=float(resolved_amount),
        tx_count_24h=tx_count_24h,
        avg_tx_amount_7d=avg_tx_amount_7d,
        max_tx_amount_30d=max_tx_amount_30d,
    )

    if auto_push:
        store.push_online_features(
            feature_view_name="user_transaction_stats",
            entity_row={"user_id": resolved_user_id},
            feature_values={
                "tx_count_24h": tx_count_24h + 1,
                "avg_tx_amount_7d": round(
                    0.85 * avg_tx_amount_7d + 0.15 * float(resolved_amount), 2
                ),
                "max_tx_amount_30d": round(
                    max(max_tx_amount_30d, float(resolved_amount)), 2
                ),
            },
            principal_role=x_principal_role,
        )

    inference_ms = (time.perf_counter() - t_inf_0) * 1000.0
    total_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "user_id": resolved_user_id,
        "current_amount": round(float(resolved_amount), 2),
        "fraud_probability": round(fraud_prob, 5),
        "is_fraud_prediction": bool(fraud_prob >= tau_red),
        "triage_zone": triage_zone,
        "decision": decision,
        "reason_codes": reason_codes,
        "features_used": feature_vector,
        "feature_freshness_seconds": freshness_sec,
        "active_online_backend": store.active_online_backend,
        "principal_role": x_principal_role,
        "latency_ms": {
            "online_store_fetch_ms": round(online_fetch_ms, 3),
            "model_inference_ms": round(inference_ms, 3),
            "total_ms": round(total_ms, 3),
        },
    }
