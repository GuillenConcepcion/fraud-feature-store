"""
Feast-Compatible FeatureStore Engine fulfilling the 3 Enterprise Feature Store Pillars:

1. Searchable Feature Registry (`search_features`, `get_data_lineage`, duplicate prevention):
   Stores feature definitions, tags, owners, transformation formulas, and data sources
   in `registry.db` to prevent duplication and maximize feature reuse across teams.
2. Hybrid Batch & Online Processing (`get_historical_features`, `materialize_incremental`,
   `get_online_features`, `push_online_features`):
   High-throughput Parquet Point-in-Time joins for training + sub-millisecond SQLite WAL / Redis
   serving and streaming updates for real-time predictions.
3. Security & Governance (`check_acl`, `governance_audit_log`, `get_audit_logs`):
   Role-Based Access Control Lists (ACLs), immutable audit logging of every read/write/denial,
   and end-to-end data provenance tracking for regulatory compliance (PCI-DSS / GDPR).

Author: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""

from __future__ import annotations

import json
import sqlite3
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import yaml

from feature_repo.features import (
    ACL_POLICIES,
    ENTITIES_SCHEMA,
    FEATURE_SERVICE_NAME,
    FEATURE_VIEWS_SCHEMA,
)


@dataclass
class HistoricalRetrievalJob:
    """Wrapper matching Feast's `RetrievalJob.to_df()` API."""

    _df: pd.DataFrame

    def to_df(self) -> pd.DataFrame:
        return self._df


@dataclass
class OnlineResponse:
    """Wrapper matching Feast's `OnlineResponse.to_dict()` and `.to_df()` API."""

    _data: Dict[str, List[Any]]
    _freshness_seconds: Dict[str, Optional[float]]

    def to_dict(self) -> Dict[str, List[Any]]:
        return self._data

    def to_df(self) -> pd.DataFrame:
        return pd.DataFrame(self._data)

    @property
    def freshness_seconds(self) -> Dict[str, Optional[float]]:
        """Seconds elapsed since the entity features were materialized or pushed."""
        return self._freshness_seconds


class FeatureStore:
    """
    Production-grade Feast `FeatureStore(repo_path="feature_repo")` engine with:
    - Searchable Feature Catalog & Provenance Lineage (`search_features`, `get_data_lineage`).
    - Duplicate Feature Prevention (`register_feature_definition`).
    - Role-Based Access Control Lists (ACL) & Immutable Compliance Audit Log (`check_acl`, `get_audit_logs`).
    - Thread-safe Hybrid Offline (`.parquet`) and Online (`SQLite WAL` / `Redis`) stores.
    """

    def __init__(
        self,
        repo_path: Optional[Path | str] = "feature_repo",
        config_file: str = "feature_store.yaml",
    ) -> None:
        base_dir = Path(__file__).resolve().parents[2]
        candidate = Path(repo_path) if repo_path else (base_dir / "feature_repo")
        if not candidate.is_absolute():
            if (Path.cwd() / candidate).exists():
                candidate = Path.cwd() / candidate
            else:
                candidate = base_dir / candidate
        self.repo_path = candidate.resolve()
        self.config_path = self.repo_path / config_file
        if not self.config_path.exists():
            raise FileNotFoundError(f"Feature store config not found: {self.config_path}")

        with open(self.config_path, "r", encoding="utf-8") as f:
            self.config: Dict[str, Any] = yaml.safe_load(f)

        self.project: str = self.config.get("project", "fraud_detection")
        self.provider: str = self.config.get("provider", "local")

        reg_cfg = self.config.get("registry", "data/registry.db")
        reg_rel = (
            reg_cfg.get("path", "data/registry.db")
            if isinstance(reg_cfg, dict)
            else str(reg_cfg)
        )
        self.registry_path = (self.repo_path / reg_rel).resolve()

        online_cfg = self.config.get("online_store", {})
        self.online_type: str = str(online_cfg.get("type", "sqlite")).lower()
        online_rel = online_cfg.get("path", "data/online_store.db")
        self.online_db_path = (self.repo_path / online_rel).resolve()
        self.redis_conn_str: str = online_cfg.get("connection_string", "localhost:6379")

        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        self.online_db_path.parent.mkdir(parents=True, exist_ok=True)

        self.feature_views: Dict[str, Dict[str, Any]] = {
            fv["name"]: fv for fv in FEATURE_VIEWS_SCHEMA
        }

        self._write_lock = threading.RLock()
        self._thread_local = threading.local()

        self._redis_client: Any = None
        self.active_online_backend: str = "sqlite_wal"
        if self.online_type == "redis":
            self._init_redis_or_fallback()

        self._tables_initialized: bool = False
        self._acl_lookup_cache: Dict[Tuple[str, str], set[str]] = {
            (fv_name, act): set(roles)
            for fv_name, acts in ACL_POLICIES.items()
            for act, roles in acts.items()
        }

    def _init_redis_or_fallback(self) -> None:
        try:
            import redis  # type: ignore

            host_port = self.redis_conn_str.split(",")[0].strip()
            host, port_str = (
                host_port.split(":", 1) if ":" in host_port else (host_port, "6379")
            )
            client = redis.Redis(
                host=host,
                port=int(port_str),
                decode_responses=True,
                socket_connect_timeout=0.35,
            )
            client.ping()
            self._redis_client = client
            self.active_online_backend = "redis"
        except Exception:
            self._redis_client = None
            self.active_online_backend = "sqlite_wal_fallback"

    def _get_sqlite_conn(self) -> sqlite3.Connection:
        conn: Optional[sqlite3.Connection] = getattr(
            self._thread_local, "sqlite_conn", None
        )
        if conn is None:
            conn = sqlite3.connect(
                str(self.online_db_path), timeout=15.0, check_same_thread=False
            )
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA busy_timeout=5000;")
            self._thread_local.sqlite_conn = conn
        return conn

    def _get_registry_conn(self) -> sqlite3.Connection:
        conn: Optional[sqlite3.Connection] = getattr(
            self._thread_local, "registry_conn", None
        )
        if conn is None:
            conn = sqlite3.connect(
                str(self.registry_path), timeout=15.0, check_same_thread=False
            )
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA busy_timeout=5000;")
            self._thread_local.registry_conn = conn
        return conn

    def _ensure_governance_tables(self) -> None:
        """Initialize searchable catalog, lineage, and immutable audit log tables in `registry.db`."""
        with self._write_lock:
            reg_conn = self._get_registry_conn()
            reg_conn.execute(
                """
                CREATE TABLE IF NOT EXISTS registry_catalog (
                    object_type TEXT NOT NULL,
                    object_name TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (object_type, object_name)
                )
                """
            )
            reg_conn.execute(
                """
                CREATE TABLE IF NOT EXISTS feature_search_index (
                    feature_fqn TEXT PRIMARY KEY,
                    feature_view TEXT NOT NULL,
                    feature_name TEXT NOT NULL,
                    dtype TEXT NOT NULL,
                    description TEXT NOT NULL,
                    tags_json TEXT NOT NULL,
                    owner TEXT NOT NULL,
                    domain TEXT NOT NULL,
                    source_path TEXT NOT NULL,
                    transformation_lineage TEXT NOT NULL,
                    pii_classification TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            reg_conn.execute(
                """
                CREATE TABLE IF NOT EXISTS governance_audit_log (
                    audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_utc TEXT NOT NULL,
                    principal_role TEXT NOT NULL,
                    action TEXT NOT NULL,
                    target_resource TEXT NOT NULL,
                    status TEXT NOT NULL,
                    details_json TEXT NOT NULL
                )
                """
            )
            reg_conn.commit()

    def _ensure_sqlite_tables(self) -> None:
        with self._write_lock:
            conn = self._get_sqlite_conn()
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS online_feature_values (
                    feature_view TEXT NOT NULL,
                    entity_key TEXT NOT NULL,
                    feature_name TEXT NOT NULL,
                    value_json TEXT NOT NULL,
                    event_ts TEXT NOT NULL,
                    materialized_at TEXT NOT NULL,
                    PRIMARY KEY (feature_view, entity_key, feature_name)
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_online_lookup
                ON online_feature_values (feature_view, entity_key)
                """
            )
            conn.commit()

    # ==========================================================================
    # PILAR 3: SEGURIDAD Y GOBERNANZA (ACLs + REGISTRO DE AUDITORÍA INMUTABLE)
    # ==========================================================================
    def _record_audit_event(
        self,
        principal_role: str,
        action: str,
        target_resource: str,
        status: str,
        details: Dict[str, Any],
    ) -> None:
        """Append an immutable compliance audit entry in `governance_audit_log`."""
        self._ensure_governance_tables()
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._write_lock:
            reg_conn = self._get_registry_conn()
            reg_conn.execute(
                """
                INSERT INTO governance_audit_log
                (timestamp_utc, principal_role, action, target_resource, status, details_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    now_iso,
                    principal_role,
                    action,
                    target_resource,
                    status,
                    json.dumps(details),
                ),
            )
            reg_conn.commit()

    def check_acl(
        self,
        principal_role: str,
        action: str,
        feature_view_name: str = "user_transaction_stats",
        audit_on_success: bool = False,
        details: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """
        Verify Role-Based Access Control (ACL) permissions in O(1) time before executing
        an action (`READ_ONLINE`, `READ_OFFLINE`, `WRITE_PUSH`, `MATERIALIZE`, `ADMIN_APPLY`).
        Raises `PermissionError` and logs `ACL_DENIED` if unauthorized.
        """
        allowed_set = self._acl_lookup_cache.get((feature_view_name, action))
        if allowed_set is None:
            policy = ACL_POLICIES.get(feature_view_name, {})
            allowed_set = set(policy.get(action, ["admin"]))

        if principal_role not in allowed_set:
            info = details or {}
            self._record_audit_event(
                principal_role=principal_role,
                action=action,
                target_resource=feature_view_name,
                status="ACL_DENIED",
                details={
                    **info,
                    "allowed_roles": sorted(allowed_set),
                    "reason": f"Role '{principal_role}' lacks '{action}' permission on '{feature_view_name}'.",
                },
            )
            raise PermissionError(
                f"ACL Security Violation: Role '{principal_role}' is not authorized for "
                f"action '{action}' on FeatureView '{feature_view_name}'."
            )

        if audit_on_success:
            self._record_audit_event(
                principal_role=principal_role,
                action=action,
                target_resource=feature_view_name,
                status="AUTHORIZED",
                details=details or {},
            )
        return True

    def get_audit_logs(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Retrieve the most recent governance and security audit log entries."""
        self._ensure_governance_tables()
        reg_conn = self._get_registry_conn()
        cursor = reg_conn.execute(
            """
            SELECT audit_id, timestamp_utc, principal_role, action, target_resource, status, details_json
            FROM governance_audit_log
            ORDER BY audit_id DESC
            LIMIT ?
            """,
            (limit,),
        )
        return [
            {
                "audit_id": row[0],
                "timestamp_utc": row[1],
                "principal_role": row[2],
                "action": row[3],
                "target_resource": row[4],
                "status": row[5],
                "details": json.loads(row[6]),
            }
            for row in cursor.fetchall()
        ]

    # ==========================================================================
    # PILAR 1: REGISTRO DE CARACTERÍSTICAS CON BÚSQUEDA, LINAJE Y ANTI-DUPLICACIÓN
    # ==========================================================================
    def apply(self, principal_role: str = "data_engineer") -> Dict[str, Any]:
        """
        Equivalent to `feast apply`: validates ACLs, prevents duplicate feature
        definitions, indexes feature metadata/provenance for catalog search, and
        records an immutable audit log entry.
        """
        self._ensure_governance_tables()
        for fv_name in self.feature_views:
            self.check_acl(
                principal_role=principal_role,
                action="ADMIN_APPLY",
                feature_view_name=fv_name,
            )

        # Anti-duplication validation across FeatureViews
        seen_names: Dict[str, str] = {}
        for fv in FEATURE_VIEWS_SCHEMA:
            fv_name = fv["name"]
            for feat in fv["features"]:
                f_name = feat["name"]
                fqn = f"{fv_name}:{f_name}"
                if fqn in seen_names:
                    raise ValueError(f"Duplicate feature FQN detected in registry: {fqn}")
                seen_names[fqn] = fv_name

        now_iso = datetime.now(timezone.utc).isoformat()
        with self._write_lock:
            reg_conn = self._get_registry_conn()
            for entity in ENTITIES_SCHEMA:
                reg_conn.execute(
                    """
                    INSERT OR REPLACE INTO registry_catalog
                    (object_type, object_name, payload_json, updated_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    ("Entity", entity["name"], json.dumps(entity), now_iso),
                )
            for fv in FEATURE_VIEWS_SCHEMA:
                fv_name = fv["name"]
                reg_conn.execute(
                    """
                    INSERT OR REPLACE INTO registry_catalog
                    (object_type, object_name, payload_json, updated_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    ("FeatureView", fv_name, json.dumps(fv), now_iso),
                )
                for feat in fv["features"]:
                    fqn = f"{fv_name}:{feat['name']}"
                    reg_conn.execute(
                        """
                        INSERT OR REPLACE INTO feature_search_index
                        (feature_fqn, feature_view, feature_name, dtype, description,
                         tags_json, owner, domain, source_path, transformation_lineage,
                         pii_classification, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            fqn,
                            fv_name,
                            feat["name"],
                            feat["dtype"],
                            feat.get("description", ""),
                            json.dumps(feat.get("tags", [])),
                            fv.get("owner", "unknown"),
                            fv.get("domain", "general"),
                            fv.get("relative_source_path", fv["offline_source_path"]),
                            feat.get("transformation_lineage", ""),
                            feat.get("pii_classification", "UNCLASSIFIED"),
                            now_iso,
                        ),
                    )
            reg_conn.commit()

        self._ensure_sqlite_tables()
        self._record_audit_event(
            principal_role=principal_role,
            action="ADMIN_APPLY",
            target_resource=self.project,
            status="AUTHORIZED",
            details={"indexed_features": list(seen_names.keys())},
        )

        return {
            "project": self.project,
            "provider": self.provider,
            "configured_online_type": self.online_type,
            "active_online_backend": self.active_online_backend,
            "registry_path": str(self.registry_path),
            "online_store_path": str(self.online_db_path),
            "entities_registered": [e["name"] for e in ENTITIES_SCHEMA],
            "feature_views_registered": list(self.feature_views.keys()),
            "indexed_features_count": len(seen_names),
            "feature_service": FEATURE_SERVICE_NAME,
            "applied_at": now_iso,
        }

    def search_features(
        self,
        query: str = "",
        tag: Optional[str] = None,
        owner: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Searchable Feature Registry Catalog: finds features by keyword (name,
        description, domain, transformation formula), tag, or owner to prevent
        duplicate engineering and encourage feature reuse across teams.
        """
        self._ensure_governance_tables()
        reg_conn = self._get_registry_conn()
        cursor = reg_conn.execute(
            """
            SELECT feature_fqn, feature_view, feature_name, dtype, description,
                   tags_json, owner, domain, source_path, transformation_lineage,
                   pii_classification, updated_at
            FROM feature_search_index
            ORDER BY feature_fqn ASC
            """
        )
        rows = cursor.fetchall()
        if not rows:
            self.apply()
            return self.search_features(query=query, tag=tag, owner=owner)

        q_lower = query.strip().lower()
        results: List[Dict[str, Any]] = []
        for r in rows:
            tags_list: List[str] = json.loads(r[5])
            item = {
                "feature_fqn": r[0],
                "feature_view": r[1],
                "feature_name": r[2],
                "dtype": r[3],
                "description": r[4],
                "tags": tags_list,
                "owner": r[6],
                "domain": r[7],
                "source_path": r[8],
                "transformation_lineage": r[9],
                "pii_classification": r[10],
                "updated_at": r[11],
            }
            if q_lower:
                searchable_blob = " ".join(
                    [
                        item["feature_fqn"],
                        item["description"],
                        item["domain"],
                        item["transformation_lineage"],
                        " ".join(tags_list),
                    ]
                ).lower()
                if q_lower not in searchable_blob:
                    continue
            if tag and tag.lower() not in [t.lower() for t in tags_list]:
                continue
            if owner and owner.lower() not in item["owner"].lower():
                continue
            results.append(item)

        return results

    def validate_feature_not_duplicated(
        self, candidate_name: str, candidate_transformation: str = ""
    ) -> Dict[str, Any]:
        """
        Check whether a proposed feature already exists by name or identical
        transformation formula in the Feature Registry before creating it.
        """
        existing = self.search_features()
        for feat in existing:
            if feat["feature_name"].lower() == candidate_name.strip().lower():
                return {
                    "is_duplicate": True,
                    "reason": "EXACT_NAME_MATCH",
                    "existing_feature": feat,
                }
            if (
                candidate_transformation.strip()
                and feat["transformation_lineage"].strip().lower()
                == candidate_transformation.strip().lower()
            ):
                return {
                    "is_duplicate": True,
                    "reason": "IDENTICAL_TRANSFORMATION_LINEAGE",
                    "existing_feature": feat,
                }
        return {"is_duplicate": False, "reason": "UNIQUE_FEATURE"}

    def get_data_lineage(self) -> Dict[str, Any]:
        """Return end-to-end data provenance, upstream sources, formulas, and ACL policies."""
        features = self.search_features()
        return {
            "project": self.project,
            "entities": ENTITIES_SCHEMA,
            "feature_views_lineage": [
                {
                    "feature_view": fv["name"],
                    "owner": fv.get("owner"),
                    "domain": fv.get("domain"),
                    "version": fv.get("version"),
                    "compliance_standard": fv.get("compliance_standard"),
                    "provenance": fv.get("provenance"),
                    "acl_policy": fv.get("acl_policy"),
                    "features": [
                        f for f in features if f["feature_view"] == fv["name"]
                    ],
                }
                for fv in FEATURE_VIEWS_SCHEMA
            ],
        }

    def get_registry_metadata(self) -> Dict[str, Any]:
        self._ensure_governance_tables()
        items: List[Dict[str, Any]] = []
        reg_conn = self._get_registry_conn()
        cursor = reg_conn.execute(
            "SELECT object_type, object_name, payload_json, updated_at FROM registry_catalog"
        )
        for obj_type, obj_name, payload_str, updated_at in cursor.fetchall():
            items.append(
                {
                    "type": obj_type,
                    "name": obj_name,
                    "spec": json.loads(payload_str),
                    "updated_at": updated_at,
                }
            )
        return {
            "project": self.project,
            "provider": self.provider,
            "configured_online_type": self.online_type,
            "active_online_backend": self.active_online_backend,
            "offline_store": self.config.get("offline_store", {}),
            "online_store": self.config.get("online_store", {}),
            "registry_path": str(self.registry_path),
            "catalog_objects": items,
        }

    # ==========================================================================
    # PILAR 2: PROCESAMIENTO POR LOTES (OFFLINE) Y EN LÍNEA (ONLINE)
    # ==========================================================================
    def get_historical_features(
        self,
        entity_df: pd.DataFrame,
        features: Sequence[str],
        event_timestamp_col: str = "event_timestamp",
        principal_role: str = "ml_trainer",
    ) -> HistoricalRetrievalJob:
        """
        High-throughput Batch Point-in-Time Join from the Offline Store (`.parquet`).
        Enforces ACL `READ_OFFLINE` permission and logs audit trail.
        """
        if event_timestamp_col not in entity_df.columns:
            raise ValueError(f"entity_df must contain '{event_timestamp_col}'")

        result_df = entity_df.copy()
        result_df.columns = [c.strip() for c in result_df.columns]
        result_df[event_timestamp_col] = pd.to_datetime(
            result_df[event_timestamp_col], utc=True
        )
        result_df = result_df.sort_values(event_timestamp_col).reset_index(drop=True)

        grouped_reqs: Dict[str, List[str]] = {}
        for feat_ref in features:
            fv_name, f_name = feat_ref.split(":", 1)
            grouped_reqs.setdefault(fv_name.strip(), []).append(f_name.strip())

        for fv_name, feat_cols in grouped_reqs.items():
            if fv_name not in self.feature_views:
                raise KeyError(f"FeatureView '{fv_name}' is not registered.")
            self.check_acl(
                principal_role=principal_role,
                action="READ_OFFLINE",
                feature_view_name=fv_name,
                audit_on_success=True,
                details={"rows_requested": len(result_df), "features": feat_cols},
            )
            fv_spec = self.feature_views[fv_name]
            parquet_path = Path(fv_spec["offline_source_path"])

            entity_keys: List[str] = fv_spec["entities"]
            ts_field: str = fv_spec["timestamp_field"]
            ttl_delta = pd.Timedelta(seconds=int(fv_spec["ttl_seconds"]))

            offline_df = pd.read_parquet(parquet_path)
            offline_df.columns = [c.strip() for c in offline_df.columns]
            offline_df[ts_field] = pd.to_datetime(offline_df[ts_field], utc=True)

            sort_cols = [ts_field]
            created_col = fv_spec.get("created_timestamp_field")
            if created_col and created_col in offline_df.columns:
                sort_cols.append(created_col)

            offline_df = (
                offline_df.sort_values(sort_cols)
                .drop_duplicates(subset=entity_keys + [ts_field], keep="last")
                .sort_values(ts_field)
                .reset_index(drop=True)
            )

            sub_offline = offline_df[entity_keys + [ts_field] + feat_cols]
            result_df = pd.merge_asof(
                result_df,
                sub_offline,
                left_on=event_timestamp_col,
                right_on=ts_field,
                by=entity_keys,
                direction="backward",
                tolerance=ttl_delta,
            )

        return HistoricalRetrievalJob(_df=result_df)

    def _upsert_online_records(
        self, records: List[Tuple[str, str, str, str, str, str]]
    ) -> None:
        self._ensure_sqlite_tables()
        with self._write_lock:
            conn = self._get_sqlite_conn()
            conn.executemany(
                """
                INSERT OR REPLACE INTO online_feature_values
                (feature_view, entity_key, feature_name, value_json, event_ts, materialized_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                records,
            )
            conn.commit()

            if self._redis_client is not None:
                pipe = self._redis_client.pipeline()
                for fv_name, ent_key, f_name, val_json, ev_ts, mat_at in records:
                    redis_key = f"{self.project}:{fv_name}:{ent_key}"
                    pipe.hset(
                        redis_key,
                        mapping={
                            f_name: val_json,
                            "__event_ts__": ev_ts,
                            "__materialized_at__": mat_at,
                        },
                    )
                pipe.execute()

    def materialize_incremental(
        self,
        end_date: Optional[datetime] = None,
        start_date: Optional[datetime] = None,
        principal_role: str = "data_engineer",
    ) -> Dict[str, Any]:
        """Materialize latest offline `.parquet` snapshots to the Online Store with ACL audit."""
        t0 = time.perf_counter()
        end_ts = (
            pd.Timestamp.now(tz="UTC")
            if end_date is None
            else pd.to_datetime(end_date, utc=True)
        )
        start_ts = (
            pd.to_datetime(start_date, utc=True) if start_date is not None else None
        )
        now_iso = datetime.now(timezone.utc).isoformat()

        summary: Dict[str, int] = {}
        all_rows: List[Tuple[str, str, str, str, str, str]] = []

        for fv_name, fv_spec in self.feature_views.items():
            self.check_acl(
                principal_role=principal_role,
                action="MATERIALIZE",
                feature_view_name=fv_name,
            )
            parquet_path = Path(fv_spec["offline_source_path"])
            df = pd.read_parquet(parquet_path)
            df.columns = [c.strip() for c in df.columns]
            ts_field = fv_spec["timestamp_field"]
            df[ts_field] = pd.to_datetime(df[ts_field], utc=True)

            mask = df[ts_field] <= end_ts
            if start_ts is not None:
                mask = mask & (df[ts_field] >= start_ts)
            filtered = df.loc[mask]

            entity_keys = fv_spec["entities"]
            latest = (
                filtered.sort_values(ts_field)
                .drop_duplicates(subset=entity_keys, keep="last")
            )

            feat_names = [f["name"] for f in fv_spec["features"]]
            for _, row in latest.iterrows():
                ent_key_str = "|".join(f"{k}={int(row[k])}" for k in entity_keys)
                ev_iso = pd.Timestamp(row[ts_field]).isoformat()
                for f_name in feat_names:
                    val = row[f_name]
                    if pd.isna(val):
                        val_serialized = json.dumps(None)
                    elif isinstance(val, (int, float, bool, str)):
                        val_serialized = json.dumps(val)
                    else:
                        val_serialized = json.dumps(val.item())
                    all_rows.append(
                        (fv_name, ent_key_str, f_name, val_serialized, ev_iso, now_iso)
                    )
            summary[fv_name] = len(latest)

        self._upsert_online_records(all_rows)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self._record_audit_event(
            principal_role=principal_role,
            action="MATERIALIZE",
            target_resource="all_feature_views",
            status="AUTHORIZED",
            details={"entities_materialized": summary, "elapsed_ms": round(elapsed_ms, 2)},
        )
        return {
            "status": "MATERIALIZED",
            "active_online_backend": self.active_online_backend,
            "end_date": end_ts.isoformat(),
            "entities_materialized_per_view": summary,
            "elapsed_ms": round(elapsed_ms, 2),
        }

    def push_online_features(
        self,
        feature_view_name: str,
        entity_row: Dict[str, Any],
        feature_values: Dict[str, Any],
        event_timestamp: Optional[datetime] = None,
        principal_role: str = "fraud_scoring_service",
    ) -> Dict[str, Any]:
        """Streaming Push API (`Feast PushSource`) with ACL verification and audit log."""
        if feature_view_name not in self.feature_views:
            raise KeyError(f"FeatureView '{feature_view_name}' is not registered.")
        self.check_acl(
            principal_role=principal_role,
            action="WRITE_PUSH",
            feature_view_name=feature_view_name,
            audit_on_success=True,
            details={"entity": entity_row, "updated_features": list(feature_values.keys())},
        )
        fv_spec = self.feature_views[feature_view_name]
        entity_keys = fv_spec["entities"]
        ent_key_str = "|".join(f"{k}={int(entity_row[k])}" for k in entity_keys)

        now_utc = datetime.now(timezone.utc)
        ev_iso = (
            pd.to_datetime(event_timestamp, utc=True).isoformat()
            if event_timestamp
            else now_utc.isoformat()
        )
        now_iso = now_utc.isoformat()

        valid_feat_names = {f["name"] for f in fv_spec["features"]}
        records: List[Tuple[str, str, str, str, str, str]] = []
        for f_name, val in feature_values.items():
            if f_name not in valid_feat_names:
                continue
            records.append(
                (
                    feature_view_name,
                    ent_key_str,
                    f_name,
                    json.dumps(val),
                    ev_iso,
                    now_iso,
                )
            )

        self._upsert_online_records(records)
        return {
            "status": "PUSHED_TO_ONLINE_STORE",
            "active_online_backend": self.active_online_backend,
            "feature_view": feature_view_name,
            "entity_key": ent_key_str,
            "updated_features": list(feature_values.keys()),
            "pushed_at": now_iso,
        }

    def get_online_features(
        self,
        features: Sequence[str],
        entity_rows: Sequence[Dict[str, Any]],
        principal_role: str = "fraud_scoring_service",
        audit_log: bool = False,
    ) -> OnlineResponse:
        """
        Sub-millisecond Online Store retrieval with Role-Based Access Control (ACL).
        """
        grouped_reqs: Dict[str, List[str]] = {}
        output: Dict[str, List[Any]] = {}
        freshness_map: Dict[str, Optional[float]] = {}
        now_utc = datetime.now(timezone.utc)

        for ent_row in entity_rows:
            for k, v in ent_row.items():
                output.setdefault(k, []).append(v)

        for feat_ref in features:
            fv_name, f_name = feat_ref.split(":", 1)
            grouped_reqs.setdefault(fv_name.strip(), []).append(f_name.strip())
            output[f_name.strip()] = []

        for fv_name, feat_names in grouped_reqs.items():
            self.check_acl(
                principal_role=principal_role,
                action="READ_ONLINE",
                feature_view_name=fv_name,
                audit_on_success=audit_log,
                details={"entities_count": len(entity_rows), "features": feat_names},
            )
            fv_spec = self.feature_views[fv_name]
            entity_keys = fv_spec["entities"]

            for ent_row in entity_rows:
                ent_key_str = "|".join(f"{k}={int(ent_row[k])}" for k in entity_keys)
                fetched_map: Dict[str, Any] = {}
                mat_ts_str: Optional[str] = None

                if self._redis_client is not None:
                    redis_key = f"{self.project}:{fv_name}:{ent_key_str}"
                    raw_vals = self._redis_client.hmget(
                        redis_key, feat_names + ["__materialized_at__"]
                    )
                    for f_col, r_val in zip(feat_names, raw_vals[:-1]):
                        if r_val is not None:
                            fetched_map[f_col] = json.loads(r_val)
                    mat_ts_str = raw_vals[-1]
                else:
                    conn = self._get_sqlite_conn()
                    cursor = conn.execute(
                        """
                        SELECT feature_name, value_json, materialized_at
                        FROM online_feature_values
                        WHERE feature_view = ? AND entity_key = ?
                        """,
                        (fv_name, ent_key_str),
                    )
                    for f_col, v_json, m_at in cursor.fetchall():
                        fetched_map[f_col] = json.loads(v_json)
                        mat_ts_str = m_at

                for f_name in feat_names:
                    output[f_name].append(fetched_map.get(f_name, None))

                if mat_ts_str:
                    mat_dt = pd.to_datetime(mat_ts_str, utc=True).to_pydatetime()
                    freshness_map[ent_key_str] = round(
                        max(0.0, (now_utc - mat_dt).total_seconds()), 3
                    )
                else:
                    freshness_map[ent_key_str] = None

        return OnlineResponse(_data=output, _freshness_seconds=freshness_map)


FraudFeatureStore = FeatureStore
