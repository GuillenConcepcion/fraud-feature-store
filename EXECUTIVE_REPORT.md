# 📊 REPORTE EJECUTIVO C-LEVEL: Plataforma de Detección de Fraude en Tiempo Real y Gobernanza de Características (Feast Feature Store)

<div align="center">
  <img src="images/guillen_logo.png" alt="Guillen Concepcion Logo" width="110" onerror="this.style.display='none'"/>
  <h3>Odysseus AI Platform & Predictive MLOps Framework</h3>
  <p><strong>Autor / Lead Architect:</strong> <a href="https://www.linkedin.com/in/guillen-concepcion-25266b127">Guillén Concepción</a> <em>(Senior Data Scientist & MLOps Engineer)</em></p>
  <p>
    <a href="https://www.linkedin.com/in/guillen-concepcion-25266b127">LinkedIn</a> •
    <a href="https://github.com/GuillenConcepcion">GitHub</a> •
    <a href="mailto:guillenconcepcion@gmail.com">guillenconcepcion@gmail.com</a>
  </p>
  <p><sub><strong>Fecha de Emisión:</strong> Noviembre 2026 • <strong>Estándar de Gobernanza:</strong> PCI-DSS / GDPR Art. 22 / SEI ATAM</sub></p>
</div>

---

## 🧭 1. Síntesis Ejecutiva (Marco Estratégico CoNVO)

*(Referencia metodológica: Shron, M., 2014 — Thinking with Data: Context, Need, Vision, Outcome)*

| Dimensión CoNVO | Diagnóstico y Decisión Estratégica para Comité de Dirección |
| :--- | :--- |
| **1. Contexto (Context)** | Las pasarelas de pago y sistemas de autorización de tarjetas operan bajo una restricción dual extrema: deben decidir en **menos de 10 milisegundos** si aprueban o rechazan una transacción, enfrentando ataques coordinados de ráfaga (*Carding Bursts*) y robo de cuenta (*Account Takeover — ATO*) con una prevalencia asimétrica ($\sim 5.2\%$ de eventos fraudulentos). |
| **2. Necesidad (Need)** | Los modelos tradicionales desarrollados en entornos analíticos aislados fracasan al pasar a producción debido a tres patologías estructurales: **(a) Data Leakage temporal** al calcular agregaciones históricas sin respetar la causalidad; **(b) Training-Serving Skew** al duplicar la lógica de variables entre ciencia de datos e ingeniería de software; y **(c) Colapso de latencia** al ejecutar consultas `GROUP BY` sobre tablas históricas en el momento del pago. |
| **3. Visión (Vision)** | Implementar una arquitectura híbrida de **Feature Store basada en Feast** ([`experiments/fraud-feature-store`](file:///d:/LabD/Proyecto%20Odysseus/experiments/fraud-feature-store/README.md)) que unifique un **Catálogo con Búsqueda y Linaje**, un **Almacén Offline en Apache Parquet** con uniones exactas en el tiempo (*Point-in-Time ASOF Joins*), un **Almacén Online clave-valor (`SQLite WAL` / `Redis`)** con ingesta en streaming (*PushSource*), y una capa de **Seguridad ACL + Triaje Conformal de 3 Vías**. |
| **4. Resultado (Outcome)** | • **Latencia de recuperación online de `0.068 – 1.68 ms` ($p_{50}$)** (cumpliendo holgadamente el SLA bancario $< 10\text{ ms}$ con complejidad $O(1)$).<br>• **Discriminación Out-of-Time estacionaria verificada:** $\text{ROC-AUC} = 0.9082$, $\text{PR-AUC} = 0.7877$, $\text{Precision} = 91.67\%$, $\text{Brier Score} = 0.01437$ y **$\text{Max PSI} = 0.04952 < 0.10$ (`STABLE`)**.<br>• **0.0% Training-Serving Skew** y **100% de portabilidad Laptop $\leftrightarrow$ Cloud** sin modificar código Python. |

---

## 🏛️ 2. Narrativa Ejecutiva en 3 Actos: Del Riesgo Financiero a la Ventaja Competitiva

### Acto I — El Conflicto Operativo: La Fricción entre Seguridad y Conversión
En banca digital y comercio electrónico, bloquear por error a un cliente legítimo (*Falso Positivo / Insult Rate*) destruye el *Customer Lifetime Value (LTV)* y genera abandono inmediato del carrito. Por el contrario, aprobar un ataque de *carding* o *Account Takeover* (*Falso Negativo*) impacta directamente el estado de resultados por pérdida del principal más penalizaciones de contracargo (*chargeback fees*).

El análisis exploratorio no paramétrico sobre el flujo transaccional estacionario ([`data/user_transactions.parquet`](file:///d:/LabD/Proyecto%20Odysseus/experiments/fraud-feature-store/data/user_transactions.parquet)) revela una distribución monetaria con **asimetría positiva severa ($\text{Skewness} = 3.778$)**. Siguiendo el estándar estadístico canónico de Odysseus (prohibición de reportar medias paramétricas crudas bajo asimetría severa), el perfil central del negocio y la prueba inferencial del valor del Feature Store ([`src/eda_statistics.py`](file:///d:/LabD/Proyecto%20Odysseus/experiments/fraud-feature-store/src/eda_statistics.py)) se resumen en:

| Variable Analizada | Mediana Legítima (`IQR`) | Mediana Fraude (`IQR`) | Estadístico KS ($D_{KS}$) | Mann-Whitney U ($p$-valor) | Colinealidad (`VIF`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`current_amount` (€)** | `40.09 €` (`46.56 €`) | **`104.81 €`** (`123.52 €`) | `0.460` | $< 10^{-35}$ | `6.81` |
| **`tx_count_24h` (Feature Store)** | `1.00 tx` (`1.00 tx`) | **`6.00 tx`** (`4.00 tx`) | **`0.765`** | $< 10^{-80}$ | `1.11` |
| **`amount_to_avg_7d_ratio` (On-Demand)** | `1.03x` (`0.55x`) | **`2.61x`** (`1.61x`) | **`0.795`** | $< 10^{-90}$ | `2.95` |
| **`amount_to_max_30d_ratio` (On-Demand)** | `0.64x` (`0.52x`) | **`1.86x`** (`1.15x`) | **`0.674`** | $< 10^{-70}$ | `5.16` |

* **Hallazgo Inferencial Clave para Negocio:** El importe aislado (`current_amount`) solo alcanza una separación distributiva de $D_{KS} = 0.460$. Al contextualizar el pago contra el historial del cliente en el Feature Store (`amount_to_avg_7d_ratio` y `tx_count_24h`), la separación estadística de Kolmogorov-Smirnov aumenta a **$D_{KS} = 0.795$ ($+72.8\%$ de ganancia discriminante)** y la **Distancia Multivariante de Mahalanobis ($D_M^2$)** salta de una mediana de **`1.972`** en pagos legítimos a **`24.735`** en fraude ($12.5\times$).

### Acto II — La Intervención Arquitectónica: Los 3 Pilares del Feature Store Empresarial
Para evaluar cada pago contra el comportamiento histórico individual del cliente sin penalizar la latencia de caja, se desplegó una arquitectura gobernada por tres pilares:

```mermaid
flowchart LR
    classDef p1 fill:#0f766e,stroke:#14b8a6,color:#ffffff,stroke-width:2px;
    classDef p2 fill:#1d4ed8,stroke:#60a5fa,color:#ffffff,stroke-width:2px;
    classDef p3 fill:#6d28d9,stroke:#a78bfa,color:#ffffff,stroke-width:2px;

    P1["Pilar 1: Registro & Catálogo\n• Motor de búsqueda (search_features)\n• Linaje SQL y fuentes upstream\n• Guardia anti-duplicación"]:::p1
    P2["Pilar 2: Motor Híbrido Batch + Online\n• Offline Parquet (Point-in-Time Join)\n• Online SQLite WAL / Redis (< 1 ms)\n• Streaming PushSource en vivo"]:::p2
    P3["Pilar 3: Seguridad, ACL & Triaje\n• Listas de Control de Acceso (RBAC)\n• Bitácora inmutable (audit_log)\n• Triaje 3 Vías + Reason Codes"]:::p3

    P1 ==> P2 ==> P3
```

1. **Pilar 1 — Registro de Características con Búsqueda y Anti-Duplicación ([`store_engine.py`](file:///d:/LabD/Proyecto%20Odysseus/experiments/fraud-feature-store/src/feature_store/store_engine.py)):**
   Catálogo centralizado (`feature_search_index` en `registry.db`) que indexa definiciones, etiquetas semánticas (`#velocity`, `#7d_window`, `#30d_window`), propietario y fórmula SQL exacta, impidiendo que distintos equipos dupliquen variables o creen discrepancias semánticas.
2. **Pilar 2 — Procesamiento Híbrido por Lotes y Servicio en Línea Sub-Milisegundo ([`src/train.py`](file:///d:/LabD/Proyecto%20Odysseus/experiments/fraud-feature-store/src/train.py) & [`src/app.py`](file:///d:/LabD/Proyecto%20Odysseus/experiments/fraud-feature-store/src/app.py)):**
   * *Plano Offline (Batch):* Reconstruye el estado exacto del cliente en cada transacción pasada mediante `get_historical_features().to_df()` ($\text{feature\_timestamp} \le \text{event\_timestamp}$).
   * *Plano Online (Tiempo Real):* Sirve `tx_count_24h`, `avg_tx_amount_7d` y `max_tx_amount_30d` en $< 1\text{ ms}$ y actualiza los contadores instantáneamente tras cada intento mediante `POST /features/push`.
3. **Pilar 3 — Seguridad ACL, Registro de Auditoría y Triaje Financiero de 3 Vías:**
   * *Gobernanza y Cumplimiento (PCI-DSS / GDPR Art. 22):* Control de acceso por rol (`ACL_POLICIES`), bitácora inmutable (`governance_audit_log`) y emisión automática de **Banking Reason Codes** auditables.

### Acto III — El Impacto Cuantitativo y Operacional
La combinación de `HistGradientBoostingClassifier` ponderado por costo con **Calibración Isotónica Monótona (PAVA)** permite transformar el score del modelo en una probabilidad verdadera ($\text{Brier Score} = 0.01437$) que alimenta una matriz de decisión de tres zonas:

| Zona de Triaje Conformal | Rango de Probabilidad Calibrada $\hat{P}_{\text{PAVA}}$ | Acción Automática en Pasarela | Objetivo Financiero y de Experiencia de Usuario |
| :--- | :---: | :--- | :--- |
| 🟢 **`ZONA_VERDE`** | $\hat{P} < 0.08$ | **Aprobación Instantánea (`< 2 ms`)** | Cero fricción para el $\sim 92\%$ del tráfico legítimo habitual. |
| 🟡 **`ZONA_ÁMBAR`** | $0.08 \le \hat{P} < 0.50$ | **Desafío 2FA / Biometría en App** | Retiene ventas legítimas atípicas (viajes/compras grandes) filtrando bots. |
| 🔴 **`ZONA_ROJA`** | $\hat{P} \ge 0.50$ | **Bloqueo Inmediato + Alerta** | Detiene ataques de *Carding* y *ATO* con una precisión del **$91.67\%$**. |

---

## ⚖️ 3. Argumentación Formal de Ingeniería (Estructura de Toulmin)

*(Referencia metodológica: Toulmin, S., 1958 / Shron, M., 2014)*

* **Afirmación (*Claim*):** La adopción de la arquitectura híbrida Feast (`Offline Parquet` + `Online SQLite WAL / Redis` + `Streaming PushSource`) es condición necesaria y suficiente para escalar el modelo de detección de fraude a producción bancaria cumpliendo simultáneamente con el SLA de latencia ($< 10\text{ ms}$) y las auditorías regulatorias de riesgo.
* **Evidencia Empírica (*Data*):**
  1. **Tabla de Desempeño Out-of-Time y Latencia ([`artifacts/training_report.json`](file:///d:/LabD/Proyecto%20Odysseus/experiments/fraud-feature-store/artifacts/training_report.json)):**

| Indicador Clave de Rendimiento (KPI) | Valor Empírico Medido | Umbral / SLA Objetivo | Estado de Cumplimiento |
| :--- | :---: | :---: | :---: |
| **Latencia Mediana Online Store ($p_{50}$)** | **`0.068 ms` – `1.686 ms`** | $< 10.000\text{ ms}$ | ✅ **Superado ($O(1)$ sub-2 ms)** |
| **Latencia Cola Online Store ($p_{95}$)** | **`0.085 ms` – `2.070 ms`** | $< 15.000\text{ ms}$ | ✅ **Superado ($5.7\times$ menor cola $p_{95}$)** |
| **ROC-AUC (Partición Temporal Out-of-Time)** | **`0.9082`** | $\ge 0.9000$ | ✅ **Superado (Estacionario sin leakage)** |
| **PR-AUC (Average Precision en Desbalance)** | **`0.7877`** | $\ge 0.7500$ | ✅ **Superado (+3.8 pts)** |
| **Error de Calibración (Brier Score Loss)** | **`0.01437`** | $\le 0.0350$ | ✅ **Excelente Calibración PAVA** |
| **Precisión en Zona Roja ($\tau_{\text{red}} = 0.50$)** | **`91.67%`** (`F1: 0.8250`) | $\ge 85.00\%$ | ✅ **Mínima Fricción a Clientes** |
| **Estabilidad Distributiva (Max PSI Drift)** | **`0.04952`** | $< 0.1000$ | ✅ **Estable (`STABLE < 0.10`)** |
| **Cobertura de Pruebas E2E y Concurrencia** | **`4 / 4 Suites (100%)`** | $100\%$ | ✅ **8 Hilos Thread-Safe + ACL** |

* **Garantía Lógica (*Warrant*):** Dado que una consulta clave-valor indexada por entidad (`user_id`) en memoria/WAL tiene complejidad temporal asintótica $O(1)$ frente a la complejidad $O(N)$ de escanear archivos históricos, la latencia en el punto de venta permanece invariante aunque el historial crezca de $6,000$ a $100,000,000$ de transacciones.
* **Respaldo Científico y Arquitectónico (*Backing*):** Fundamentado en los estándares del **Software Engineering Institute (SEI)** (*Bass, Clements & Kazman, 2021 — Cap. 9 Performance & Cap. 11 Security*), calibración isotónica no paramétrica (*Zadrozny & Elkan, KDD 2002*) y detección de *Data Drift* mediante **Population Stability Index (PSI)**.
* **Refutación y Mitigación de Riesgos (*Rebuttals & Qualifiers*):**
  * *Riesgo 1 — Caída del clúster Redis en producción:* Mitigado mediante el patrón *Adapter* en [`store_engine.py`](file:///d:/LabD/Proyecto%20Odysseus/experiments/fraud-feature-store/src/feature_store/store_engine.py), que conmuta automáticamente a `sqlite_wal_fallback` sin interrumpir el flujo de pagos.
  * *Riesgo 2 — Obsolescencia de variables entre ejecuciones del ETL batch (*Feature Staleness*):* Mitigado mediante el canal `POST /features/push` (`PushSource`) que actualiza la velocidad en tiempo real y audita `feature_freshness_seconds` en cada respuesta.
  * *Riesgo 3 — Desplazamiento distributivo (*Concept/Data Drift*):* Monitoreado continuamente vía `GET /monitoring/drift` ($\text{PSI} \ge 0.25$ dispara alerta automática de reentrenamiento `@champion`).

---

## 🗺️ 4. Hoja de Ruta de Escalado a Producción Cloud (Zero-Code-Change Migration)

La migración desde este entorno validado hacia infraestructura Cloud corporativa no requiere refactorizar [`src/train.py`](file:///d:/LabD/Proyecto%20Odysseus/experiments/fraud-feature-store/src/train.py) ni [`src/app.py`](file:///d:/LabD/Proyecto%20Odysseus/experiments/fraud-feature-store/src/app.py); se ejecuta promoviendo [`feature_repo/feature_store_cloud.yaml`](file:///d:/LabD/Proyecto%20Odysseus/experiments/fraud-feature-store/feature_repo/feature_store_cloud.yaml):

1. **Fase 1 (Almacén Online Distribuido):** Conmutar `online_store.type: redis` apuntando a **AWS ElastiCache** o **GCP Memorystore** con TLS activo.
2. **Fase 2 (Almacén Offline Lakehouse):** Conmutar `offline_store.type: bigquery` (o **Snowflake / AWS Athena**) sobre tablas particionadas por `event_timestamp`.
3. **Fase 3 (Registro y Gobernanza Centralizada):** Alojar `registry.db` en un bucket versionado **GCS / AWS S3** con políticas IAM vinculadas a `ACL_POLICIES`.
4. **Fase 4 (Serving Elástico):** Desplegar la imagen rootless ([`Dockerfile`](file:///d:/LabD/Proyecto%20Odysseus/experiments/fraud-feature-store/Dockerfile), `UID 10001`) en **Google Cloud Run** o **Kubernetes (EKS/GKE)** con autoescalado horizontal por RPS.

---

## 🔗 5. Índice de Artefactos Auditables del Proyecto

* 📄 **Documentación Técnica Principal:** [`README.md`](file:///d:/LabD/Proyecto%20Odysseus/experiments/fraud-feature-store/README.md)
* 🖥️ **Dashboard Ejecutivo HTML5 Autónomo:** [`artifacts/fraud_feature_store_dashboard.html`](file:///d:/LabD/Proyecto%20Odysseus/experiments/fraud-feature-store/artifacts/fraud_feature_store_dashboard.html)
* 🎛️ **Cockpit Operacional Streamlit (`:8501`):** [`src/dashboard.py`](file:///d:/LabD/Proyecto%20Odysseus/experiments/fraud-feature-store/src/dashboard.py)
* ⚡ **Microservicio FastAPI (`:8005`):** [`src/app.py`](file:///d:/LabD/Proyecto%20Odysseus/experiments/fraud-feature-store/src/app.py)
* 🧠 **Pipeline de Entrenamiento Point-in-Time:** [`src/train.py`](file:///d:/LabD/Proyecto%20Odysseus/experiments/fraud-feature-store/src/train.py)
* 🏛️ **Motor Unificado Feast (Registry, ACL, Audit & Online/Offline):** [`src/feature_store/store_engine.py`](file:///d:/LabD/Proyecto%20Odysseus/experiments/fraud-feature-store/src/feature_store/store_engine.py)
* 🧪 **Suite de Verificación Automatizada (4/4 Passed):** [`tests/test_fraud_feature_store.py`](file:///d:/LabD/Proyecto%20Odysseus/experiments/fraud-feature-store/tests/test_fraud_feature_store.py)
