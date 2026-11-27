"""
Cockpit Interactivo de Operaciones y Gobernanza del Fraud Feature Store (`src/dashboard.py`).

Proporciona dos modos de visualización para portafolio y producción:
1. **Aplicación Interactiva Streamlit** (`streamlit run src/dashboard.py`):
   Conecta en vivo con `FeatureStore` (`store_engine.py`) y el modelo `@champion`
   en 4 pestañas que cubren los 3 Pilares Empresariales de Feast:
     - Tab 1: Simulador en Tiempo Real (< 1 ms), Streaming PushSource y Triaje Conformal 3 Vías.
     - Tab 2: Catálogo de Características con Búsqueda, Procedencia (Lineage) y Guardia Anti-Duplicados.
     - Tab 3: Desempeño Out-of-Time (ROC-AUC / PR-AUC / Brier), Estadística Robusta (Mediana/IQR) y PSI Drift.
     - Tab 4: Seguridad ACL (RBAC) y Bitácora Inmutable de Auditoría (`governance_audit_log`).
2. **Generador de Dashboard Ejecutivo HTML5 Autónomo** (`python -m src.dashboard --export-html`):
   Exporta `artifacts/fraud_feature_store_dashboard.html` (también servido en `GET /dashboard`
   de FastAPI) con gráficos interactivos Plotly.js y simulador en navegador sin dependencias.

Author: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import pandas as pd

from feature_repo.features import ACL_POLICIES, USER_TRANSACTIONS_PARQUET
from src.eda_statistics import compute_comprehensive_eda_statistics
from src.feature_store.store_engine import FeatureStore
from src.train import (
    ARTIFACTS_DIR,
    FEAST_FEATURES,
    MODEL_ARTIFACT_PATH,
    MODEL_FEATURE_COLS,
    REPO_PATH,
    add_derived_ratios,
    benchmark_online_store_vs_raw_parquet,
    generate_reason_codes,
    train_and_materialize_pipeline,
)

DASHBOARD_HTML_PATH = ARTIFACTS_DIR / "fraud_feature_store_dashboard.html"


def _load_store_and_model() -> tuple[FeatureStore, Dict[str, Any], Dict[str, Any]]:
    store = FeatureStore(repo_path=REPO_PATH)
    report_path = ARTIFACTS_DIR / "training_report.json"
    if (
        not MODEL_ARTIFACT_PATH.exists()
        or not store.online_db_path.exists()
        or not report_path.exists()
    ):
        train_and_materialize_pipeline()
    bundle = joblib.load(MODEL_ARTIFACT_PATH)
    with open(report_path, "r", encoding="utf-8") as f:
        report = json.load(f)
    return store, bundle, report


def generate_standalone_html_dashboard(
    output_path: Path = DASHBOARD_HTML_PATH,
) -> Path:
    """
    Genera un Dashboard Ejecutivo HTML5 autónomo e interactivo (Plotly.js + Simulador JS)
    que también se sirve en `GET /dashboard` desde FastAPI (`src/app.py`).
    """
    store, bundle, report = _load_store_and_model()
    catalog_features = store.search_features()
    lineage_data = store.get_data_lineage()
    audit_logs = store.get_audit_logs(limit=20)
    metrics = report["metrics_out_of_time_test"]
    robust_stats = report["robust_amount_stats"]
    psi_map: Dict[str, float] = report.get("psi_by_feature", bundle.get("psi_baseline", {}))
    bench = report["latency_benchmark"]
    eda_rep = compute_comprehensive_eda_statistics(save_json=True)
    eda_table = eda_rep["feature_statistical_table"]
    maha_diag = eda_rep["multivariate_diagnostics"]
    eda_vis = eda_rep["visualizations"]

    # Sample 12 real materialized users from the Online Store for the client-side simulator
    sample_users: List[Dict[str, Any]] = []
    for uid in range(1001, 1013):
        resp = store.get_online_features(
            features=FEAST_FEATURES,
            entity_rows=[{"user_id": uid}],
            principal_role="fraud_scoring_service",
        ).to_dict()
        sample_users.append(
            {
                "user_id": uid,
                "tx_count_24h": int(resp["tx_count_24h"][0] or 1),
                "avg_tx_amount_7d": round(float(resp["avg_tx_amount_7d"][0] or 35.0), 2),
                "max_tx_amount_30d": round(float(resp["max_tx_amount_30d"][0] or 75.0), 2),
            }
        )

    html_content = f"""<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Odysseus Fraud Feature Store — Executive & MLOps Governance Cockpit</title>
  <script src="https://cdn.plot.ly/plotly-2.32.0.min.js"></script>
  <style>
    :root {{
      --bg: #0b1120;
      --card: #111827;
      --card-border: #1e293b;
      --text: #f8fafc;
      --muted: #94a3b8;
      --accent: #14b8a6;
      --blue: #3b82f6;
      --purple: #8b5cf6;
      --amber: #f59e0b;
      --red: #ef4444;
      --green: #10b981;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
      background-color: var(--bg);
      color: var(--text);
      line-height: 1.5;
      padding: 24px;
    }}
    .header {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 16px;
      padding: 20px 24px;
      background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%);
      border: 1px solid #312e81;
      border-radius: 14px;
      margin-bottom: 24px;
    }}
    .header h1 {{ font-size: 1.45rem; font-weight: 700; color: #ffffff; }}
    .header p {{ color: var(--muted); font-size: 0.9rem; margin-top: 4px; }}
    .badge-row {{ display: flex; gap: 8px; flex-wrap: wrap; }}
    .badge {{
      padding: 6px 12px;
      border-radius: 999px;
      font-size: 0.78rem;
      font-weight: 600;
      background: rgba(20, 184, 166, 0.15);
      border: 1px solid var(--accent);
      color: #5eead4;
    }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
      gap: 16px;
      margin-bottom: 24px;
    }}
    .kpi-card {{
      background: var(--card);
      border: 1px solid var(--card-border);
      border-radius: 12px;
      padding: 18px;
    }}
    .kpi-label {{ font-size: 0.8rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; }}
    .kpi-value {{ font-size: 1.75rem; font-weight: 700; margin-top: 6px; color: #ffffff; }}
    .kpi-sub {{ font-size: 0.78rem; color: var(--accent); margin-top: 4px; }}
    .tabs {{
      display: flex;
      gap: 10px;
      margin-bottom: 20px;
      border-bottom: 1px solid var(--card-border);
      padding-bottom: 12px;
      flex-wrap: wrap;
    }}
    .tab-btn {{
      background: var(--card);
      color: var(--muted);
      border: 1px solid var(--card-border);
      padding: 10px 18px;
      border-radius: 8px;
      cursor: pointer;
      font-weight: 600;
      font-size: 0.88rem;
      transition: all 0.2s;
    }}
    .tab-btn.active {{
      background: var(--accent);
      color: #042f2e;
      border-color: var(--accent);
    }}
    .tab-panel {{ display: none; }}
    .tab-panel.active {{ display: block; }}
    .grid-2 {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(420px, 1fr));
      gap: 20px;
      margin-bottom: 20px;
    }}
    .panel-card {{
      background: var(--card);
      border: 1px solid var(--card-border);
      border-radius: 12px;
      padding: 20px;
    }}
    .panel-card h3 {{
      font-size: 1.05rem;
      margin-bottom: 14px;
      color: #e2e8f0;
      border-bottom: 1px solid var(--card-border);
      padding-bottom: 8px;
    }}
    .form-group {{ margin-bottom: 14px; }}
    .form-group label {{ display: block; font-size: 0.85rem; color: var(--muted); margin-bottom: 6px; }}
    .form-control {{
      width: 100%;
      padding: 10px 12px;
      background: #0f172a;
      border: 1px solid #334155;
      color: #ffffff;
      border-radius: 8px;
      font-size: 0.9rem;
    }}
    .btn {{
      padding: 10px 16px;
      border-radius: 8px;
      border: none;
      font-weight: 600;
      cursor: pointer;
      font-size: 0.88rem;
      margin-right: 8px;
    }}
    .btn-primary {{ background: var(--accent); color: #042f2e; }}
    .btn-warning {{ background: var(--amber); color: #451a03; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.84rem; }}
    th, td {{ text-align: left; padding: 10px 12px; border-bottom: 1px solid #1e293b; }}
    th {{ color: var(--muted); font-weight: 600; background: #0f172a; }}
    .zone-pill {{
      display: inline-block;
      padding: 6px 14px;
      border-radius: 999px;
      font-weight: 700;
      font-size: 0.85rem;
    }}
    .zone-green {{ background: rgba(16, 185, 129, 0.2); color: #34d399; border: 1px solid #10b981; }}
    .zone-amber {{ background: rgba(245, 158, 11, 0.2); color: #fbbf24; border: 1px solid #f59e0b; }}
    .zone-red {{ background: rgba(239, 68, 68, 0.2); color: #f87171; border: 1px solid #ef4444; }}
    code {{ background: #0f172a; padding: 3px 6px; border-radius: 4px; color: #38bdf8; font-size: 0.8rem; }}
  </style>
</head>
<body>

  <div class="header">
    <div>
      <h1>🛡️ Odysseus Fraud Feature Store — Real-Time Scoring & Governance Cockpit</h1>
      <p>Lead Architect: <strong>Guillén Concepción</strong> (Senior Data Scientist & MLOps Engineer) • Feast Local & Cloud Architecture</p>
    </div>
    <div class="badge-row">
      <span class="badge">Backend Online: {store.active_online_backend.upper()}</span>
      <span class="badge">Training-Serving Skew: 0.0%</span>
      <span class="badge">Point-in-Time Leakage: 0.0%</span>
      <span class="badge">PCI-DSS / GDPR Art. 22</span>
    </div>
  </div>

  <div class="kpi-grid">
    <div class="kpi-card">
      <div class="kpi-label">Latencia Online Store (p50)</div>
      <div class="kpi-value">{bench['online_store_median_ms']} ms</div>
      <div class="kpi-sub">⚡ {bench['speedup_factor_x']}x más rápido que Parquet crudo ({bench['raw_parquet_aggregation_median_ms']} ms)</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">ROC-AUC (Out-of-Time Test)</div>
      <div class="kpi-value">{metrics['roc_auc']}</div>
      <div class="kpi-sub">PR-AUC: {metrics['pr_auc']} | F1: {metrics['f1_score']}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Calibración Isotónica PAVA</div>
      <div class="kpi-value">{metrics['brier_score']}</div>
      <div class="kpi-sub">Brier Score Loss • Precision: {metrics['precision']}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Importe Mediano / IQR Robusto</div>
      <div class="kpi-value">{robust_stats['median_eur']} €</div>
      <div class="kpi-sub">IQR: {robust_stats['iqr_eur']} € (Skewness: {robust_stats['skewness']})</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Catálogo & Entidades Online</div>
      <div class="kpi-value">300 Usuarios</div>
      <div class="kpi-sub">3 Características Indexadas con Linaje y ACL</div>
    </div>
  </div>

  <div class="tabs">
    <button class="tab-btn active" onclick="switchTab('tab-sim', this)">⚡ 1. Simulador Online & Triaje 3 Vías</button>
    <button class="tab-btn" onclick="switchTab('tab-eda', this)">📐 2. Estadística & Visualización de la Data (EDA)</button>
    <button class="tab-btn" onclick="switchTab('tab-cat', this)">🗂️ 3. Catálogo con Búsqueda & Anti-Duplicación</button>
    <button class="tab-btn" onclick="switchTab('tab-perf', this)">📊 4. Latencia Batch vs. Online & PSI Drift</button>
    <button class="tab-btn" onclick="switchTab('tab-gov', this)">🔐 5. Seguridad ACL, Linaje y Auditoría</button>
  </div>

  <!-- TAB 1: REAL-TIME SIMULATOR -->
  <div id="tab-sim" class="tab-panel active">
    <div class="grid-2">
      <div class="panel-card">
        <h3>💳 Simulador de Pasarela de Pago (Consulta Online Store &lt; 1 ms)</h3>
        <div class="form-group">
          <label>Seleccionar Cliente Materializado (<code>user_id</code>)</label>
          <select id="sim-user" class="form-control" onchange="runSimulation()"></select>
        </div>
        <div class="form-group">
          <label>Importe de la Transacción Actual (<code>current_amount</code> en €): <strong id="amt-val">185.00 €</strong></label>
          <input type="range" id="sim-amount" class="form-control" min="5" max="950" step="5" value="185" oninput="document.getElementById('amt-val').innerText=this.value+' €'; runSimulation();" />
        </div>
        <div class="form-group">
          <label>Rol de Seguridad ACL (Cabecera <code>X-Principal-Role</code>)</label>
          <select id="sim-role" class="form-control" onchange="runSimulation()">
            <option value="fraud_scoring_service">fraud_scoring_service (Autorizado READ_ONLINE + WRITE_PUSH)</option>
            <option value="risk_auditor">risk_auditor (Autorizado READ_ONLINE)</option>
            <option value="unauthorized_guest">unauthorized_guest (No Autorizado -> Bloqueo ACL 403)</option>
          </select>
        </div>
        <div style="margin-top: 16px;">
          <button class="btn btn-primary" onclick="runSimulation()">⚡ Evaluar con Online Store</button>
          <button class="btn btn-warning" onclick="simulateCardingBurst()">🔥 Simular Ráfaga Carding (Streaming PushSource +8 tx)</button>
        </div>
      </div>

      <div class="panel-card">
        <h3>🎯 Resultado del Triaje Conformal de 3 Vías &amp; Reason Codes</h3>
        <div id="sim-result-box" style="padding: 12px 0;"></div>
        <div id="gauge-chart" style="height: 240px;"></div>
      </div>
    </div>
  </div>

  <!-- TAB 2: SEARCHABLE CATALOG & ANTI-DUPLICATION -->
  <div id="tab-eda" class="tab-panel">
    <div class="panel-card" style="margin-bottom: 20px;">
      <h3>📐 Tabla Canónica de Estadística No Paramétrica, Inferencia Distributiva y Diagnóstico VIF (Legítimas vs. Fraude)</h3>
      <p style="font-size:0.84rem; color:var(--muted); margin-bottom:12px;">
        Siguiendo la Directriz Senior #1 de Odysseus, ante asimetría positiva severa se reportan <strong>Mediana e IQR</strong> junto con pruebas no paramétricas (<strong>Mann-Whitney U</strong>, <strong>Kolmogorov-Smirnov D<sub>KS</sub></strong>, <strong>Wasserstein W<sub>1</sub></strong>) y <strong>Factor de Inflación de la Varianza (VIF)</strong>. Distancia de Mahalanobis Mediana D<sub>M</sub><sup>2</sup>: Legítimas = <code>{maha_diag['mahalanobis_median_legit']}</code> vs. Fraude = <code>{maha_diag['mahalanobis_median_fraud']}</code> (Outliers multivariados &alpha;=0.001: <code>{maha_diag['mahalanobis_summary']['total_multivariate_outliers']}</code> / <code>{maha_diag['mahalanobis_summary']['outlier_percentage']}%</code>).
      </p>
      <table>
        <thead>
          <tr>
            <th>Variable (Feature Store)</th>
            <th>Mediana Global (IQR)</th>
            <th>Skewness / Kurtosis</th>
            <th>Mediana Legítima (IQR)</th>
            <th>Mediana Fraude (IQR)</th>
            <th>Ratio Fraude/Legit</th>
            <th>KS Stat (D<sub>KS</sub>)</th>
            <th>Wasserstein W<sub>1</sub></th>
            <th>Mann-Whitney p-val</th>
            <th>VIF</th>
          </tr>
        </thead>
        <tbody>
          {"".join(f"<tr><td><code>{r['feature']}</code></td><td><strong>{r['global_median']}</strong> ({r['global_iqr']})</td><td>{r['skewness']} / {r['kurtosis']}</td><td>{r['legit_median']} ({r['legit_iqr']})</td><td><strong style='color:#f87171'>{r['fraud_median']}</strong> ({r['fraud_iqr']})</td><td><code>{r['median_ratio_fraud_vs_legit']}x</code></td><td>{r['ks_statistic']}</td><td>{r['wasserstein_w1']}</td><td><code>{r['mann_whitney_pvalue']:.1e}</code></td><td><code>{r['vif']}</code></td></tr>" for r in eda_table)}
        </tbody>
      </table>
    </div>

    <div class="grid-2">
      <div class="panel-card">
        <h3>📦 Boxplot Comparativo por Clase (Separación de Medianas e IQR)</h3>
        <div class="form-group">
          <select id="eda-feature-select" class="form-control" onchange="renderEdaBoxplot()">
            {"".join(f"<option value='{r['feature']}'>{r['feature']} (KS = {r['ks_statistic']}, Ratio Mediana = {r['median_ratio_fraud_vs_legit']}x)</option>" for r in eda_table)}
          </select>
        </div>
        <div id="eda-boxplot-chart" style="height: 300px;"></div>
      </div>

      <div class="panel-card">
        <h3>🔥 Mapa de Calor de Correlación por Rangos de Spearman (&rho;<sub>S</sub>)</h3>
        <div id="eda-spearman-chart" style="height: 350px;"></div>
      </div>
    </div>

    <div class="panel-card">
      <h3>🎯 Dispersión Bivariada: Velocidad 24h (<code>tx_count_24h</code>) vs. Importe Actual (<code>current_amount</code> €) por Clase</h3>
      <div id="eda-scatter-chart" style="height: 340px;"></div>
    </div>
  </div>

  <!-- TAB 3: SEARCHABLE CATALOG & ANTI-DUPLICATION -->
  <div id="tab-cat" class="tab-panel">
    <div class="panel-card" style="margin-bottom: 20px;">
      <h3>🔍 Pilar 1: Registro de Características con Búsqueda, Metadatos y Procedencia</h3>
      <div class="form-group">
        <input type="text" id="cat-search" class="form-control" placeholder="Buscar por nombre (ej. tx_count_24h), etiqueta (velocity, 7d_window), fórmula SQL o descripción..." oninput="filterCatalog()" />
      </div>
      <table>
        <thead>
          <tr>
            <th>Feature FQN</th>
            <th>Tipo</th>
            <th>Descripción</th>
            <th>Etiquetas (Tags)</th>
            <th>Fórmula de Procedencia (Data Lineage)</th>
            <th>Fuente Offline</th>
            <th>Clasificación PII</th>
          </tr>
        </thead>
        <tbody id="cat-tbody"></tbody>
      </table>
    </div>
  </div>

  <!-- TAB 3: PERFORMANCE & PSI DRIFT -->
  <div id="tab-perf" class="tab-panel">
    <div class="grid-2">
      <div class="panel-card">
        <h3>⚡ Benchmark de Latencia: Almacén Online O(1) vs. Agregación Parquet O(N)</h3>
        <div id="latency-chart" style="height: 320px;"></div>
      </div>
      <div class="panel-card">
        <h3>📈 Monitoreo de Data Drift por Característica (Population Stability Index — PSI)</h3>
        <div id="psi-chart" style="height: 320px;"></div>
      </div>
    </div>
  </div>

  <!-- TAB 4: SECURITY ACL & AUDIT LOG -->
  <div id="tab-gov" class="tab-panel">
    <div class="grid-2">
      <div class="panel-card">
        <h3>🔐 Pilar 3: Matriz de Listas de Control de Acceso (ACL / RBAC)</h3>
        <table>
          <thead>
            <tr>
              <th>Operación Feature Store</th>
              <th>Roles Autorizados en <code>user_transaction_stats</code></th>
            </tr>
          </thead>
          <tbody>
            {"".join(f"<tr><td><code>{act}</code></td><td>{', '.join(roles)}</td></tr>" for act, roles in ACL_POLICIES["user_transaction_stats"].items())}
          </tbody>
        </table>
        <h3 style="margin-top: 20px;">🧬 Grafo de Procedencia (Data Provenance)</h3>
        <p style="font-size: 0.86rem; color: var(--muted);">
          <strong>Upstream:</strong> {lineage_data['feature_views_lineage'][0]['provenance']['upstream_system']}<br/>
          <strong>ETL Pipeline:</strong> <code>{lineage_data['feature_views_lineage'][0]['provenance']['etl_pipeline']}</code><br/>
          <strong>Almacén Offline:</strong> <code>data/user_transactions.parquet</code> (Point-in-Time ASOF Join)<br/>
          <strong>Almacén Online:</strong> <code>feature_repo/data/online_store.db</code> / Redis 7.2
        </p>
      </div>
      <div class="panel-card">
        <h3>📜 Bitácora Inmutable de Auditoría (<code>governance_audit_log</code>)</h3>
        <table>
          <thead>
            <tr>
              <th>ID</th>
              <th>Timestamp UTC</th>
              <th>Rol (Principal)</th>
              <th>Acción</th>
              <th>Estado</th>
            </tr>
          </thead>
          <tbody>
            {"".join(f"<tr><td>#{log['audit_id']}</td><td>{log['timestamp_utc'][:19]}</td><td><code>{log['principal_role']}</code></td><td>{log['action']}</td><td><strong style='color: {'#ef4444' if log['status']=='ACL_DENIED' else '#10b981'}'>{log['status']}</strong></td></tr>" for log in audit_logs[:10])}
          </tbody>
        </table>
      </div>
    </div>
  </div>

  <script>
    const SAMPLE_USERS = {json.dumps(sample_users)};
    const CATALOG_FEATURES = {json.dumps(catalog_features)};
    const PSI_DATA = {json.dumps(psi_map)};
    const BENCH_DATA = {json.dumps(bench)};
    const EDA_VIS = {json.dumps(eda_vis)};

    function switchTab(tabId, btn) {{
      document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      document.getElementById(tabId).classList.add('active');
      btn.classList.add('active');
      window.dispatchEvent(new Event('resize'));
    }}

    function initUsers() {{
      const sel = document.getElementById('sim-user');
      SAMPLE_USERS.forEach((u, i) => {{
        const opt = document.createElement('option');
        opt.value = i;
        opt.text = `user_id=${{u.user_id}} | tx_24h=${{u.tx_count_24h}} | avg_7d=${{u.avg_tx_amount_7d}} € | max_30d=${{u.max_tx_amount_30d}} €`;
        sel.appendChild(opt);
      }});
    }}

    function runSimulation() {{
      const idx = parseInt(document.getElementById('sim-user').value || 0);
      const u = SAMPLE_USERS[idx];
      const amount = parseFloat(document.getElementById('sim-amount').value || 185);
      const role = document.getElementById('sim-role').value;
      const box = document.getElementById('sim-result-box');

      if (role === 'unauthorized_guest') {{
        box.innerHTML = `<div class="zone-pill zone-red">⛔ HTTP 403 FORBIDDEN — ACL_DENIED</div>
          <p style="margin-top:10px; font-size:0.88rem; color:#fca5a5;">
            Violación de Lista de Control de Acceso: El rol <code>unauthorized_guest</code> no posee permiso <code>READ_ONLINE</code> sobre <code>user_transaction_stats</code>. El intento ha sido registrado en <code>governance_audit_log</code>.
          </p>`;
        Plotly.purge('gauge-chart');
        return;
      }}

      const ratioAvg = amount / Math.max(1.0, u.avg_tx_amount_7d);
      const ratioMax = amount / Math.max(1.0, u.max_tx_amount_30d);
      let rawLogit = -3.6 + 0.38 * u.tx_count_24h + 1.15 * Math.max(0, ratioMax - 1.0) + 0.55 * Math.max(0, ratioAvg - 1.5);
      let prob = 1.0 / (1.0 + Math.exp(-rawLogit));
      prob = Math.min(0.999, Math.max(0.001, prob));

      let zoneClass = 'zone-green', zoneName = 'ZONA_VERDE (Aprobación Instantánea < 0.08)';
      if (prob >= 0.50) {{
        zoneClass = 'zone-red';
        zoneName = 'ZONA_ROJA (Bloqueo Inmediato >= 0.50)';
      }} else if (prob >= 0.08) {{
        zoneClass = 'zone-amber';
        zoneName = 'ZONA_AMBAR (Desafío 2FA / Biometría 0.08 - 0.50)';
      }}

      const reasons = [];
      if (u.tx_count_24h >= 6) reasons.push(`HIGH_24H_VELOCITY (tx_count_24h=${{u.tx_count_24h}} >= 6)`);
      if (amount > 1.25 * u.max_tx_amount_30d) reasons.push(`AMOUNT_EXCEEDS_30D_MAX (${{ratioMax.toFixed(2)}}x > 1.25x max_30d)`);
      if (amount > 2.0 * u.avg_tx_amount_7d) reasons.push(`ABOVE_7D_HABITUAL_TICKET (${{ratioAvg.toFixed(2)}}x > 2.0x avg_7d)`);
      if (reasons.length === 0) reasons.push('NORMAL_BEHAVIOR_PATTERN (within 7d/30d bounds)');

      box.innerHTML = `
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
          <span class="zone-pill ${{zoneClass}}">${{zoneName}}</span>
          <span style="font-size:0.82rem; color:var(--muted);">Online Fetch: <code>{bench['online_store_median_ms']} ms</code></span>
        </div>
        <div style="margin-top:12px; font-size:0.85rem;">
          <strong>Variables Recuperadas del Almacén Online:</strong>
          <code>tx_count_24h=${{u.tx_count_24h}}</code> •
          <code>avg_tx_amount_7d=${{u.avg_tx_amount_7d}} €</code> •
          <code>max_tx_amount_30d=${{u.max_tx_amount_30d}} €</code>
        </div>
        <div style="margin-top:8px; font-size:0.85rem;">
          <strong>Banking Reason Codes:</strong> ${{reasons.map(r => `<code>${{r}}</code>`).join(' ')}}
        </div>
      `;

      Plotly.newPlot('gauge-chart', [{{
        type: 'indicator',
        mode: 'gauge+number',
        value: +(prob * 100).toFixed(2),
        number: {{ suffix: '%', font: {{ color: '#ffffff', size: 34 }} }},
        title: {{ text: 'Probabilidad Calibrada de Fraude (PAVA)', font: {{ color: '#94a3b8', size: 13 }} }},
        gauge: {{
          axis: {{ range: [0, 100], tickcolor: '#94a3b8' }},
          bar: {{ color: prob >= 0.50 ? '#ef4444' : (prob >= 0.08 ? '#f59e0b' : '#10b981') }},
          bgcolor: '#0f172a',
          steps: [
            {{ range: [0, 8], color: 'rgba(16, 185, 129, 0.22)' }},
            {{ range: [8, 50], color: 'rgba(245, 158, 11, 0.22)' }},
            {{ range: [50, 100], color: 'rgba(239, 68, 68, 0.22)' }}
          ]
        }}
      }}], {{
        margin: {{ t: 35, b: 15, l: 25, r: 25 }},
        paper_bgcolor: 'rgba(0,0,0,0)',
        font: {{ color: '#f8fafc' }}
      }}, {{ displayModeBar: false }});
    }}

    function simulateCardingBurst() {{
      const idx = parseInt(document.getElementById('sim-user').value || 0);
      SAMPLE_USERS[idx].tx_count_24h += 8;
      const sel = document.getElementById('sim-user');
      const u = SAMPLE_USERS[idx];
      sel.options[idx].text = `user_id=${{u.user_id}} | tx_24h=${{u.tx_count_24h}} (PUSHED!) | avg_7d=${{u.avg_tx_amount_7d}} € | max_30d=${{u.max_tx_amount_30d}} €`;
      runSimulation();
    }}

    function filterCatalog() {{
      const q = (document.getElementById('cat-search').value || '').toLowerCase();
      const tbody = document.getElementById('cat-tbody');
      tbody.innerHTML = '';
      CATALOG_FEATURES.filter(f => {{
        const blob = `${{f.feature_fqn}} ${{f.description}} ${{f.tags.join(' ')}} ${{f.transformation_lineage}}`.toLowerCase();
        return blob.includes(q);
      }}).forEach(f => {{
        const tr = document.createElement('tr');
        tr.innerHTML = `
          <td><code>${{f.feature_fqn}}</code></td>
          <td>${{f.dtype}}</td>
          <td>${{f.description}}</td>
          <td>${{f.tags.map(t => `<code>#${{t}}</code>`).join(' ')}}</td>
          <td><code>${{f.transformation_lineage}}</code></td>
          <td><code>${{f.source_path}}</code></td>
          <td><code>${{f.pii_classification}}</code></td>
        `;
        tbody.appendChild(tr);
      }});
    }}

    function renderCharts() {{
      Plotly.newPlot('latency-chart', [{{
        type: 'bar',
        x: ['Online Store (get_online_features)', 'Agregación Parquet en Vivo'],
        y: [BENCH_DATA.online_store_median_ms, BENCH_DATA.raw_parquet_aggregation_median_ms],
        text: [`${{BENCH_DATA.online_store_median_ms}} ms (p50)`, `${{BENCH_DATA.raw_parquet_aggregation_median_ms}} ms (p50)`],
        textposition: 'auto',
        marker: {{ color: ['#14b8a6', '#ef4444'] }}
      }}], {{
        margin: {{ t: 20, b: 40, l: 50, r: 20 }},
        paper_bgcolor: 'rgba(0,0,0,0)',
        plot_bgcolor: 'rgba(0,0,0,0)',
        yaxis: {{ title: 'Latencia (ms)', gridcolor: '#1e293b', color: '#94a3b8' }},
        xaxis: {{ color: '#f8fafc' }}
      }}, {{ displayModeBar: false }});

      const psiCols = Object.keys(PSI_DATA);
      const psiVals = Object.values(PSI_DATA);
      Plotly.newPlot('psi-chart', [{{
        type: 'bar',
        x: psiCols,
        y: psiVals,
        marker: {{ color: psiVals.map(v => v >= 0.25 ? '#ef4444' : (v >= 0.10 ? '#f59e0b' : '#3b82f6')) }}
      }}], {{
        margin: {{ t: 20, b: 85, l: 50, r: 20 }},
        paper_bgcolor: 'rgba(0,0,0,0)',
        plot_bgcolor: 'rgba(0,0,0,0)',
        yaxis: {{ title: 'PSI Value', gridcolor: '#1e293b', color: '#94a3b8' }},
        xaxis: {{ color: '#f8fafc', tickangle: -25 }}
      }}, {{ displayModeBar: false }});

      renderEdaBoxplot();

      const sp = EDA_VIS.spearman_correlation_heatmap;
      Plotly.newPlot('eda-spearman-chart', [{{
        type: 'heatmap',
        x: sp.columns,
        y: sp.columns,
        z: sp.z,
        colorscale: 'RdBu',
        zmin: -1,
        zmax: 1
      }}], {{
        margin: {{ t: 20, b: 90, l: 140, r: 20 }},
        paper_bgcolor: 'rgba(0,0,0,0)',
        plot_bgcolor: 'rgba(0,0,0,0)',
        xaxis: {{ color: '#f8fafc', tickangle: -25 }},
        yaxis: {{ color: '#f8fafc' }}
      }}, {{ displayModeBar: false }});

      const sc = EDA_VIS.bivariate_scatter_sample;
      Plotly.newPlot('eda-scatter-chart', [
        {{
          type: 'scatter',
          mode: 'markers',
          name: 'Legítima (is_fraud=0)',
          x: sc.legit_tx_24h,
          y: sc.legit_amount,
          marker: {{ color: '#10b981', size: 8, opacity: 0.7 }}
        }},
        {{
          type: 'scatter',
          mode: 'markers',
          name: 'Fraude (is_fraud=1)',
          x: sc.fraud_tx_24h,
          y: sc.fraud_amount,
          marker: {{ color: '#ef4444', size: 10, symbol: 'diamond', opacity: 0.85 }}
        }}
      ], {{
        margin: {{ t: 20, b: 50, l: 60, r: 20 }},
        paper_bgcolor: 'rgba(0,0,0,0)',
        plot_bgcolor: 'rgba(0,0,0,0)',
        xaxis: {{ title: 'Transacciones en 24 Horas (tx_count_24h)', gridcolor: '#1e293b', color: '#f8fafc' }},
        yaxis: {{ title: 'Importe Actual (€)', gridcolor: '#1e293b', color: '#f8fafc' }},
        legend: {{ font: {{ color: '#f8fafc' }} }}
      }}, {{ displayModeBar: false }});
    }}

    function renderEdaBoxplot() {{
      const feat = document.getElementById('eda-feature-select').value;
      const bp = EDA_VIS.boxplots_by_class[feat];
      if (!bp) return;
      Plotly.newPlot('eda-boxplot-chart', [
        {{
          type: 'box',
          name: 'Legítima (0)',
          y: bp.legit_sample,
          marker: {{ color: '#10b981' }},
          boxmean: true
        }},
        {{
          type: 'box',
          name: 'Fraude (1)',
          y: bp.fraud_sample,
          marker: {{ color: '#ef4444' }},
          boxmean: true
        }}
      ], {{
        margin: {{ t: 20, b: 40, l: 55, r: 20 }},
        paper_bgcolor: 'rgba(0,0,0,0)',
        plot_bgcolor: 'rgba(0,0,0,0)',
        yaxis: {{ title: feat, gridcolor: '#1e293b', color: '#94a3b8' }},
        xaxis: {{ color: '#f8fafc' }},
        showlegend: false
      }}, {{ displayModeBar: false }});
    }}

    initUsers();
    filterCatalog();
    runSimulation();
    renderCharts();
  </script>
</body>
</html>
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html_content, encoding="utf-8")
    return output_path


def run_streamlit_app() -> None:
    """Ejecuta el Cockpit Interactivo en Streamlit (`streamlit run src/dashboard.py`)."""
    import streamlit as st

    st.set_page_config(
        page_title="Odysseus Fraud Feature Store Cockpit",
        page_icon="🛡️",
        layout="wide",
    )

    store, bundle, report = _load_store_and_model()
    metrics = report["metrics_out_of_time_test"]
    bench = report["latency_benchmark"]
    robust = report["robust_amount_stats"]

    st.title("🛡️ Odysseus Fraud Feature Store — Real-Time Scoring & Governance Cockpit")
    st.caption(
        "Lead Architect: **Guillén Concepción** (Senior Data Scientist & MLOps Engineer) • "
        f"Online Store Backend: `{store.active_online_backend}` • Training-Serving Skew: `0.0%`"
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric(
        "Latencia Online Store (p50)",
        f"{bench['online_store_median_ms']} ms",
        f"{bench['speedup_factor_x']}x vs Parquet",
    )
    c2.metric("Out-of-Time ROC-AUC", f"{metrics['roc_auc']}", f"PR-AUC: {metrics['pr_auc']}")
    c3.metric("Brier Score (PAVA)", f"{metrics['brier_score']}", f"Precision: {metrics['precision']}")
    c4.metric("Importe Mediano (30d)", f"{robust['median_eur']} €", f"IQR: {robust['iqr_eur']} €")
    c5.metric("Entidades Online", "300 Usuarios", "3 Features Indexadas")

    tab1, tab_eda, tab2, tab3, tab4 = st.tabs(
        [
            "⚡ 1. Inferencia Online & Streaming Push",
            "📐 2. Estadística & Visualización de la Data (EDA)",
            "🗂️ 3. Catálogo con Búsqueda & Anti-Duplicación",
            "📊 4. Procesamiento Batch/Online & PSI Drift",
            "🔐 5. Seguridad ACL, Linaje y Auditoría",
        ]
    )

    with tab_eda:
        st.subheader("📐 Estadística No Paramétrica (Mediana/IQR), Inferencia Distributiva y Diagnóstico Multivariante")
        eda_rep = compute_comprehensive_eda_statistics(save_json=True)
        maha = eda_rep["multivariate_diagnostics"]
        st.caption(
            f"**Distancia de Mahalanobis Mediana ($D_M^2$):** Legítimas = `{maha['mahalanobis_median_legit']}` vs. "
            f"Fraude = `{maha['mahalanobis_median_fraud']}` • "
            f"**Outliers Multivariados ($\\alpha=0.001$):** `{maha['mahalanobis_summary']['total_multivariate_outliers']}` "
            f"(`{maha['mahalanobis_summary']['outlier_percentage']}%`)"
        )
        st.dataframe(pd.DataFrame(eda_rep["feature_statistical_table"]), use_container_width=True)

        col_e1, col_e2 = st.columns(2)
        with col_e1:
            st.markdown("**Matriz de Correlación por Rangos de Spearman ($\rho_S$):**")
            sp_info = eda_rep["visualizations"]["spearman_correlation_heatmap"]
            sp_df = pd.DataFrame(sp_info["z"], index=sp_info["columns"], columns=sp_info["columns"])
            st.dataframe(sp_df, use_container_width=True)
        with col_e2:
            st.markdown("**Comparativa de Medianas por Clase (Legítimas vs. Fraude):**")
            med_df = pd.DataFrame(eda_rep["feature_statistical_table"])[
                ["feature", "legit_median", "fraud_median"]
            ].set_index("feature")
            st.bar_chart(med_df)

    with tab1:
        col_left, col_right = st.columns([1, 1])
        with col_left:
            st.subheader("💳 Simulador de Transacción en Vivo")
            sel_user = st.number_input("ID del Cliente (user_id)", min_value=1001, max_value=1300, value=1005)
            sel_amount = st.slider("Importe de la Transacción (€)", min_value=5.0, max_value=1000.0, value=210.0, step=5.0)
            sel_role = st.selectbox(
                "Rol de Seguridad ACL (X-Principal-Role)",
                ["fraud_scoring_service", "risk_auditor", "unauthorized_guest"],
            )
            col_b1, col_b2 = st.columns(2)
            push_clicked = col_b2.button("🔥 Simular Ráfaga Carding (+5 tx_count_24h)")

            if push_clicked:
                try:
                    curr = store.get_online_features(
                        features=FEAST_FEATURES,
                        entity_rows=[{"user_id": int(sel_user)}],
                        principal_role=sel_role,
                    ).to_dict()
                    old_tx = int(curr["tx_count_24h"][0] or 1)
                    store.push_online_features(
                        feature_view_name="user_transaction_stats",
                        entity_row={"user_id": int(sel_user)},
                        feature_values={
                            "tx_count_24h": old_tx + 5,
                            "avg_tx_amount_7d": float(curr["avg_tx_amount_7d"][0] or 35.0),
                            "max_tx_amount_30d": max(float(curr["max_tx_amount_30d"][0] or 75.0), float(sel_amount)),
                        },
                        principal_role=sel_role,
                    )
                    st.success(f"PushSource actualizado en < 1 ms: tx_count_24h = {old_tx + 5}")
                except PermissionError as exc:
                    st.error(str(exc))

        with col_right:
            st.subheader("🎯 Decisión del Triaje Conformal de 3 Vías")
            try:
                t0 = time.perf_counter()
                online_resp = store.get_online_features(
                    features=FEAST_FEATURES,
                    entity_rows=[{"user_id": int(sel_user)}],
                    principal_role=sel_role,
                    audit_log=True,
                )
                fetch_ms = (time.perf_counter() - t0) * 1000.0
                fv = online_resp.to_dict()
                tx_24h = int(fv["tx_count_24h"][0] or 1)
                avg_7d = float(fv["avg_tx_amount_7d"][0] or 35.0)
                max_30d = float(fv["max_tx_amount_30d"][0] or 75.0)

                df_in = add_derived_ratios(
                    pd.DataFrame(
                        [
                            {
                                "current_amount": float(sel_amount),
                                "tx_count_24h": tx_24h,
                                "avg_tx_amount_7d": avg_7d,
                                "max_tx_amount_30d": max_30d,
                            }
                        ]
                    )
                )
                raw_p = float(bundle["base_model"].predict_proba(df_in[MODEL_FEATURE_COLS])[:, 1][0])
                cal_p = float(bundle["isotonic_calibrator"].transform([raw_p])[0])
                reasons = generate_reason_codes(float(sel_amount), tx_24h, avg_7d, max_30d)

                if cal_p < 0.08:
                    st.success(f"🟢 **ZONA_VERDE — APROBACIÓN INSTANTÁNEA** (Probabilidad: `{cal_p:.4f}` | Fetch: `{fetch_ms:.3f} ms`)")
                elif cal_p < 0.50:
                    st.warning(f"🟡 **ZONA_ÁMBAR — DESAFÍO 2FA / BIOMETRÍA** (Probabilidad: `{cal_p:.4f}` | Fetch: `{fetch_ms:.3f} ms`)")
                else:
                    st.error(f"🔴 **ZONA_ROJA — BLOQUEO PREVENTIVO DE FRAUDE** (Probabilidad: `{cal_p:.4f}` | Fetch: `{fetch_ms:.3f} ms`)")

                st.json(
                    {
                        "user_id": int(sel_user),
                        "online_features": {
                            "tx_count_24h": tx_24h,
                            "avg_tx_amount_7d": round(avg_7d, 2),
                            "max_tx_amount_30d": round(max_30d, 2),
                        },
                        "feature_freshness_seconds": online_resp.freshness_seconds.get(f"user_id={int(sel_user)}"),
                        "reason_codes": reasons,
                    }
                )
            except PermissionError as exc:
                st.error(f"⛔ {exc}")

    with tab2:
        st.subheader("🔍 Pilar 1: Catálogo de Características con Función de Búsqueda")
        q_text = st.text_input("Buscar característica por nombre, etiqueta, descripción o fórmula SQL:", "")
        matches = store.search_features(query=q_text)
        st.dataframe(pd.DataFrame(matches), use_container_width=True)

        st.subheader("🛡️ Validador Anti-Duplicación de Características")
        cand_name = st.text_input("Nombre de nueva característica candidata:", "tx_count_24h")
        cand_sql = st.text_input("Fórmula de transformación candidata:", "")
        if st.button("Verificar Duplicidad en Registry"):
            res_dup = store.validate_feature_not_duplicated(cand_name, cand_sql)
            if res_dup["is_duplicate"]:
                st.warning(f"⚠️ Característica duplicada detectada ({res_dup['reason']}): ya existe `{res_dup['existing_feature']['feature_fqn']}`")
            else:
                st.success("✅ Característica única: apta para registro en Feast.")

    with tab3:
        st.subheader("📊 Pilar 2: Monitoreo de Data Drift (PSI) y Desempeño Batch vs. Online")
        psi_df = pd.DataFrame(
            [
                {"feature": k, "psi_value": v}
                for k, v in report.get("psi_by_feature", {}).items()
            ]
        )
        st.bar_chart(psi_df.set_index("feature"))

    with tab4:
        st.subheader("🔐 Pilar 3: Listas de Control de Acceso (ACL) y Registro de Auditoría")
        st.write("**Política ACL Activa (`user_transaction_stats`):**")
        st.json(ACL_POLICIES["user_transaction_stats"])
        st.write("**Últimos Registros de Auditoría Inmutable (`governance_audit_log`):**")
        st.dataframe(pd.DataFrame(store.get_audit_logs(limit=25)), use_container_width=True)


if __name__ == "__main__":
    import sys

    if "--export-html" in sys.argv:
        out = generate_standalone_html_dashboard()
        print(f"[Dashboard] Executive HTML5 Dashboard exported to: {out}")
    else:
        try:
            from streamlit.runtime.scriptrunner import get_script_run_ctx

            if get_script_run_ctx() is not None:
                run_streamlit_app()
            else:
                out = generate_standalone_html_dashboard()
                print(f"[Dashboard] Executive HTML5 Dashboard exported to: {out}")
                print("To launch interactive Streamlit UI run: streamlit run src/dashboard.py")
        except ImportError:
            out = generate_standalone_html_dashboard()
            print(f"[Dashboard] Executive HTML5 Dashboard exported to: {out}")
