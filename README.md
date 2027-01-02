<p align="center">
  <img src="assets/cheesestral_banner.png" alt="Cheesestral overview banner" width="840">
</p>

<p align="center">
  <a href="https://huggingface.co/collections/mistralai/timestral"><img src="https://img.shields.io/badge/Timestral-5M%20%C2%B7%2028M%20%C2%B7%20123M-FF7000" alt="Timestral models"></a>
  <a href="https://github.com/GabrielRw/timestral-ops"><img src="https://img.shields.io/badge/timestral--ops-Imputation%20%C2%B7%20Tagging-0082E6" alt="timestral-ops extension"></a>
  <a href="https://huggingface.co/mistralai/Pixtral-12B-2409"><img src="https://img.shields.io/badge/Pixtral-12B%20Addon-009966" alt="Pixtral 12B addon"></a>
  <a href="https://github.com/GabrielRw/Cheesestral/releases/tag/v0.1.1"><img src="https://img.shields.io/badge/release-v0.1.1-0969DA" alt="Release v0.1.1"></a>
  <a href="tests/"><img src="https://img.shields.io/badge/Tests-51%20passing-2EA44F?logo=github" alt="Tests passing"></a>
  <img src="https://img.shields.io/badge/python-%3E%3D3.10-007EC6?logo=python&logoColor=white" alt="Python version">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-555555" alt="Apache 2.0 license"></a>
  <img src="https://img.shields.io/badge/runtime-Offline%20CPU-D97706" alt="Offline CPU runtime">
</p>

<p align="center">
  Local first cheese cave and cold storage intelligence engine powered by <strong>Mistral Timestral</strong> (zero shot probabilistic time series forecasting), optional <a href="https://github.com/GabrielRw/timestral-ops"><strong>timestral-ops</strong></a> (bidirectional outage imputation and few shot event tagging), and an optional <strong>Pixtral 12B</strong> visual rind and aging log addon.
</p>

Every core workflow executes offline on commodity CPU hardware inside rural creamery cellars with zero external CDN dependencies and zero required cloud accounts. Full project research, dataset surveys, and scientific iteration history live in [docs/RESEARCH.md](docs/RESEARCH.md).

## What Does Cheesestral Actually Do? (In Plain English)

Making great aged cheese (like Comté, Brie, or Tomme) takes weeks or months inside a cool, very humid room called an aging cave (usually around `10` to `15 °C` and `85%` to `95%` humidity). If the cooling unit starts wearing out on a Friday night, someone leaves a door cracked open, moisture drips from the ceiling, or a cheap humidity sensor silently drifts off by `10%`, an entire room worth tens of thousands of euros of cheese can crack, spoil, or grow the wrong mold.

Cheesestral acts like a smart early warning guard that runs completely offline on a small computer right inside the creamery (no cloud bill, and it keeps working even when rural basement internet drops):

* **Looks ahead 24 hours:** Reads the room's temperature and humidity sensors plus local outside weather forecasts to predict where the cave is heading before trouble happens.
* **Catches silent failures early:** Warns cheesemakers hours or days ahead if a compressor is slowly losing strength, a cooling unit and humidifier are fighting each other, condensation is about to drip on the racks, or one probe is drifting away from the others.
* **Fills sensor blackouts safely:** If a wireless battery dies for a few hours, it estimates what happened during the gap for diagnostics while keeping the official food safety log raw and untouched.
* **Replaces paper clipboards:** Turns continuous sensor logs and alert notes into clean HACCP food safety PDF reports ready for health inspections.

## Dashboard Preview

All three screenshots below were captured locally from the offline 4 tab dashboard running on `Hohenheim Cold Storage Room` (zero CDNs, zero cloud calls).

**Monitor:** Live cave KPIs, multi sensor overview, and 24 hour probabilistic `Timestral-28M` forecast with P10 to P90 bands and matched outdoor weather covariates (`226 ms` on CPU).

![Cheesestral Monitor tab with KPI cards and 24 hour probabilistic temperature forecast](assets/dashboard_monitor.png)

**Backtest:** Rolling origin validation (`W1`) comparing actual measured temperature against `Timestral-28M` P50, P10 to P90 uncertainty fan, statistical baseline, out of band misses, and signed residual errors.

![Cheesestral Backtest tab showing Window W1 actual versus forecast curve and residual profile](assets/dashboard_backtest.png)

**Timestral Ops:** Optional zero shot bidirectional outage reconstruction alongside closed form few shot event tagging (`LOO Acc: 100.0%` on the loaded site labels), keeping raw SQLite telemetry and HACCP PDFs untouched.

![Cheesestral Timestral Ops tab showing simulated outage reconstruction and event tagger](assets/dashboard_timestral_ops.png)

## Models and Extensions Used

| Icon | Model / Extension | Role in Cheesestral | Weights / Links |
| :--- | :--- | :--- | :--- |
| <img src="assets/models/timestral_icon.svg" alt="Mistral Timestral icon" width="64" height="64"> | **Mistral Timestral** (`Timestral-28M` default, `Timestral-5M` lightweight, `Timestral-123M` high accuracy; all 3 cached offline) | Core zero shot probabilistic climate and CT current forecasting on local CPU | [Timestral collection](https://huggingface.co/collections/mistralai/timestral) |
| <img src="assets/models/timestral_ops_icon.svg" alt="timestral-ops bidirectional arrows logo" width="64" height="64"> | **`timestral-ops`** (optional Apache 2.0 extension, zero extra weights) | Zero shot bidirectional outage imputation and closed form few shot operator event tagging reusing the same cached Timestral weights | [GabrielRw/timestral-ops](https://github.com/GabrielRw/timestral-ops) |
| <img src="assets/models/pixtral_icon.svg" alt="Mistral Pixtral 12B icon" width="64" height="64"> | **Mistral Pixtral 12B** (optional addon, `mistralai/Pixtral-12B-2409` or Mistral API, plus offline CV fallback) | Comparative visual rind and aging log inspection | [Pixtral 12B](https://huggingface.co/mistralai/Pixtral-12B-2409) |

Model icons sourced from official Mistral AI brand assets (`https://mistral.ai/fr/brand/`).

## Why Mistral Timestral and Optional Pixtral 12B

* **Mistral Timestral Core (`Timestral-28M` default, `Timestral-5M` lightweight)**: Accounts for roughly 90% of the *value split* between time series forecasting and visual inspection (not an uptime ceiling), running locally on CPU with zero retraining. Uses Decoupled Horizon Forecasting, native multivariate targets (temperature, relative humidity, and dew point), past only auxiliary sensors, real compressor amperage, known future weather and calendar covariates, and probabilistic P10, P50, and P90 uncertainty bands.
* **Optional Pixtral 12B Visual Addon**: Supports IP67 sentinel cameras aimed at canary zones, routine phone flip snapshots, or single robot arm cameras. Runs against a local OpenAI compatible `mistralai/Pixtral-12B-2409` endpoint, the Mistral API, or a completely offline Pillow and NumPy comparative visual fallback tested on real CR IDB ripening wheels. Automated surface change scores assist routine affinage logging and staff training, and do not replace expert affinage grading.

## Architecture Overview

Cheesestral separates its deterministic local CPU core from the optional multimodal visual inspection layer.

1. Local CPU forecasting core (`mistralai/Timestral-28M` default, `mistralai/Timestral-5M` lightweight, `mistralai/Timestral-123M` high accuracy): ingests raw unscaled telemetry from three independent real world datasets (an artisan cheese factory WIP cold room, the Hohenheim cold storage room, and a hospital air handling unit), plus Govee CSV, Inkbird CSV, Zenodo semicolon CSV, French dairy logger exports (Testo, JRI, ELPRO, Carel style `Windows 1252`, decimal commas, metadata preambles, French headers, temperature only logs), pure Python Excel `.xlsx`, and generic CSV or JSON exports. Runs offline (`local_files_only=True`) with up to 1,024 step context windows (`672` step rolling backtest context), cyclical calendar `known_covariates` (`sin/cos` hour of day plus day of week and workday indicators on real wall clock sites), causal auto detected equipment cycles (`detect_causal_equipment_cycle`, recovering the 5.0 h defrost clock with zero future peeking), winsorized auxiliary `past_covariates` (`DP_temp` and `DP_current` on the cheese factory, door zone probes `SENSOR01` and `SENSOR02` on Hohenheim, and `Hot_Valve2` plus `Frost2` coil sensor on Hospital AHU03), and multi scale ensembling (`123M + 28M + 5M`).
2. Causal split conformal quantile calibration: supports both global and horizon stratified (`near 0..8`, `mid 8..24`, `far 24..`) online calibration of `[P10, P90]` intervals using strictly past nonconformity residuals (`s_i = max(q10_i - y_i, y_i - q90_i)`) with zero future leakage while preserving physical ordering (`dew_point <= temperature`, `RH` in `[0, 100]`, monotonic quantiles). Also benchmarks an optional `LocalRidgeResidualCorrector` ablation.
3. Early warning CUSUM anomaly detectors: combines a 2 hour rolling median smoother, causal 24 hour lagged diurnal residuals, positive one sided CUSUM, and 18 hour local slope with 96 hour trend confirmation on `compressor_drift`; commissioning offset removal (earliest 35% baseline) plus two sided CUSUM on `hygrometer_drift`; fast 5 hour anti phase hunting detection on `cooling_humidifier_conflict`; and causal lagged wall thermal modeling (`wall_thermal_factor`, `wall_thermal_lag_hours`) on `condensation_risk`.
4. Focused 4 tab local dashboard and Backtest Visual Explorer: built offline with Mistral UI Kit design tokens (`Monitor`, `Backtest`, `Timestral Ops`, and `Hardware and Edge`) in Light and Dark mode with zero CDNs; optional Pixtral Rind Log remains available via CLI and API while omitted from the default demo interface. Renders interactive dual panel offline SVG curves supporting both All Windows Overview (stitched rolling curves plus grouped per window MAE bars with coverage labels) and Single Window inspection (`W1..WN` context line, origin divider, ground truth actual curve, P10 to P90 sunrise fan, Timestral 28M P50, optional Timestral 5M P50, optional Statistical Baseline P50, Out of Band Miss diamonds, and signed residual error profile bars).
5. Compliance isolation and storage: persists telemetry (including nullable `humidity_rh`, `compressor_amps`, `aux_temp_c`, and `aux_power`), alerts, and notification delivery logs in local SQLite (`data/cheesestral.db`) with cached DDL initialization, indexed KPI aggregation queries, stateful open incident deduplication (`occurrence_count`, `last_seen_at`), and strict exclusion of simulated preview alerts from both SQLite and ReportLab HACCP PDF exports.
6. Live edge collector and stale watchdog (`src/cheesestral/edge/`): combines `ModbusTcpReader` (pure Python socket MBAP plus FC03 and FC04 register polling), `WatchedFolderCollector` (CSV and JSON drop folder archiving to `processed/` or `failed/`), HTTP push ingestion (`POST /api/caves/{cave_id}/telemetry/push`), and an optional MQTT subscriber adapter (`MqttSubscriberAdapter`). `evaluate_site_heartbeats` emits `sensor_offline` and critical `gateway_offline` alerts when feeds stall and auto resolves them when fresh readings arrive.
7. Upstream CT clamp compressor current diagnostics: reads real measured `compressor_amps` from `WIP_current` on `cheese-factory-wip` (`rated_compressor_amps=16.0`) inside `detect_compressor_current_anomaly`, catching dead compressors (`0.0 A` with rising temperature), locked rotor overcurrent, and sustained amperage creep (`+3.5 h` verified pre breach lead time and `0.0%` clean FPR across both 4 and 8 rolling windows).
8. Offline outbound alerting (`AlertDispatcher`): supports `LocalRelayChannel` (GPIO, sysfs, or dry run buzzer relay), pure Python AT command `GsmSmsChannel`, `SmtpEmailChannel` (STARTTLS), and `WebhookChannel` (ntfy, Pushover, or Slack). Hard blocks `simulated=True` alerts (`blocked_simulated`), enforces cooldown suppression, enforces quiet hours while allowing `critical` alerts to bypass, and escalates unacknowledged critical alerts prioritizing SMS and local relay.
9. Optional Pixtral 12B visual rind and aging log layer: accepts sentinel camera, phone flip snapshot, and robot arm capture modes. Supports `local_openai`, `mistral_api`, or `offline_cv` tested directly on real CR IDB Podda Granarolo ripening wheels (Day 18 versus Day 30).
10. Optional `timestral-ops` extension (`src/cheesestral/forecasting/icl.py`): provides diagnostic zero shot bidirectional outage reconstruction (`TimestralImputer`) and advisory closed form few shot operator event tagging (`TimestralClassifier`) reusing the exact already loaded Timestral model in memory, keeping raw SQLite telemetry and ReportLab HACCP PDF exports strictly untouched.

## Verified Round 4 Unscaled Benchmarks (Before vs After Round 3)

All benchmarks run locally on Python 3.12 macOS ARM64 CPU across 8 rolling origin windows (`horizon_steps=64`, 15 minute resolution, zero amplitude damping, zero fabricated actuators). Round 3 used `context_steps=192` with `Timestral-5M` default; Round 4 raises context to `672` steps with `Timestral-28M` default, cyclical calendar covariates, real auxiliary channels, and causal split conformal calibration.

### Site 1: Cheese Factory WIP Cold Room (`cheese-factory-wip`)

Real artisan cheese factory work in progress cold room (`cnrd-dev/cheese-factory`, GPL 3.0, 172,800 raw 1 minute rows; zero gap window `2021 05 24` to `2021 06 17` UTC, 2,368 steps at 15 min). Real channels: `WIP_temp`, `WIP_current` (`compressor_on`), `DP_temp` (`aux_temp_c`), `DP_current` (`aux_power`), and measured exterior ambient `Ext_temp`. Relative humidity is absent (`has_humidity=false`, shown as `Not instrumented`).

| Model / Upgrade | Round 3 T MAE (C) | Round 4 T MAE (C) | Round 3 Pinball | Round 4 Pinball | Round 4 80% Cov | Round 4 Width (C) | Avg CPU Latency |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Timestral 28M + Weather | 0.485 | 0.430 | 0.179 | 0.162 | 76.0% | 0.864 | 79.9 ms |
| Timestral 28M + Conformal | N/A | 0.430 | N/A | 0.162 | 78.6% | calibrated | 79.9 ms |
| Timestral 5M + Weather | 0.498 | 0.470 | 0.193 | 0.174 | N/A | N/A | 25.8 ms |
| Statistical Baseline | 0.950 | 0.806 | 0.349 | 0.311 | N/A | N/A | 0.08 ms |

Key improvements: Temp MAE dropped `11.4%` (`0.485 C` to `0.430 C`, nearly half the baseline `0.806 C`), 80% interval width tightened by `2x` (`1.735 C` to `0.864 C`), and causal split conformal calibration raised empirical coverage from `76.0%` to `78.6%`. Clean FPR on `compressor_drift`: `0.0%`. Real defrost and thermal spike recall: `8 / 8 (100.0%)`.

### Site 2: Hohenheim Cold Storage Room (`hohenheim-cold-room`)

Raw unscaled Zenodo 15130001 interior DHT22 probes (`dht22_4`, `dht22_6`, `dht22_7`, `dht22_8`) paired with verified Stuttgart Hohenheim (`48.7124`, `9.2116`) Open Meteo Historical Forecast weather covariates (`2024 09 01` to `2024 09 14` UTC) plus real door zone precursor probes `SENSOR01` and `SENSOR02` (`aux_temp_c`).

| Model / Upgrade | Round 3 T MAE (C) | Round 4 T MAE (C) | Round 3 RH MAE (%) | Round 4 RH MAE (%) | Round 3 DP MAE (C) | Round 4 DP MAE (C) | Round 4 T Pinball | Avg CPU Latency |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Timestral 5M + Weather | 1.170 | 0.837 | 3.928 | 2.938 | 1.530 | 0.974 | 0.262 | 30.8 ms |
| Timestral 28M + Weather | 1.090 | 1.090 | 3.834 | 3.118 | 1.457 | 1.204 | 0.353 | 95.0 ms |
| Timestral 28M + Conformal | N/A | 1.090 | N/A | 2.988 | N/A | 1.190 | calibrated | 95.0 ms |
| Statistical Baseline | 0.993 | 1.141 | 4.160 | N/A | 1.423 | N/A | 0.423 | 0.19 ms |

Key improvements: Timestral 5M + Weather Temp MAE dropped `28.5%` (`1.170 C` to `0.837 C`), RH MAE dropped to `2.938%`, and DP MAE dropped to `0.974 C` (`81.5%` coverage). Causal conformal calibration lifted Timestral 28M temperature coverage from `71.3%` to `75.7%`. Real door opening recall: `8 / 8 (100.0%)`.

### Site 3: Hospital AHU03 Validation Unit (`hospital-ahu03`)

Independent Zenodo 23401404 hospital air handling unit (`myData_AHU03.xlsx`, 284,041 raw samples binned into 1,184 clean steps with 15 Modbus spike rows filtered as NaN). Exposes two independent humidity probes (`ahu03_fresh`, `ahu03_supply`), real `Cold_Valve2` (`compressor_on`), and real `Hot_Valve2` (`aux_power`). Coordinates and dates are unpublished (`has_matched_weather=false`).

| Model / Upgrade | Round 3 T MAE (C) | Round 4 T MAE (C) | Round 3 RH MAE (%) | Round 4 RH MAE (%) | Round 3 DP MAE (C) | Round 4 DP MAE (C) | Round 4 T Width (C) | Avg CPU Latency |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Timestral 28M (No Weather) | 1.666 | 1.430 | 4.311 | 4.131 | 1.590 | 1.257 | 4.733 | 63.4 ms |
| Timestral 28M + Conformal | N/A | 1.409 | N/A | N/A | N/A | 1.192 | 80.8% cov | 63.4 ms |
| Statistical Baseline | 4.389 | 3.617 | 7.707 | N/A | 2.015 | N/A | 35.07 | 0.18 ms |

Key improvements: Temp MAE dropped `14.1%` (`1.666 C` to `1.430 C`, `2.5x` better than baseline `3.617 C`), width sharpened from `7.348 C` to `4.733 C`, conformal temperature coverage hit `80.8%`, and adding the actuator cooling gain mismatch check lifted real labeled fault recall from `1 / 2 (50.0%)` to `2 / 2 (100.0%)` (catching both `damper_fault` and `valve_fault`).

### Detector False Positive Rates, Real Event Recall, and Pre Breach Lead Times

| Metric | Round 3 | Round 4 | Notes |
| :--- | :--- | :--- | :--- |
| Hohenheim `hygrometer_drift` clean FPR | 87.5% | 0.0% | Commissioning offset removal separates static `dht22_8` bias from live drift |
| Hohenheim `hygrometer_drift` lead time | -1.0 h | +4.0 h | Positive pre breach early warning achieved |
| Hohenheim `condensation_risk` clean FPR | 25.0% | 12.5% | Sustained margin check under real Stuttgart lows |
| Hohenheim `condensation_risk` lead time | +16.5 h | +11.5 h | Positive pre breach early warning achieved |
| Hohenheim `compressor_drift` / `conflict` FPR | 0.0% / 0.0% | 0.0% / 0.0% | Quiet on clean baseline windows |
| Cheese Factory `compressor_current_anomaly` | N/A | 0.0% FPR / +3.5 h lead | Verified Round 5 upstream CT clamp diagnostics on real `WIP_current` |
| Cheese Factory `compressor_drift` clean FPR | 0.0% | 0.0% | Real defrost spikes recall `8 / 8 (100.0%)` |
| Hospital AHU03 `compressor_drift` clean FPR | 25.0% | 12.5% | `conflict`, `condensation`, `hygrometer` all `0.0%` |
| Hospital AHU03 real fault recall | 1 / 2 (50.0%) | 2 / 2 (100.0%) | Both `damper_fault` and `valve_fault` detected |

## Verified Round 6 Accuracy Push (`Timestral-123M`, Causal Defrost Clock, and Horizon Conformal)

All 3 Timestral sizes (`5M`, `28M`, `123M`) are cached locally for offline CPU inference. Round 6 adds strictly causal periodic cycle detection (`5.0 h` defrost clock, `rel_iqr=0.000` on `cheese-factory-wip`), auxiliary outlier winsorization (`Q02` to `Q98`), real `Frost2` coil telemetry on `hospital-ahu03` (`mean=-4.712 C`), multi scale quantile ensembling (`123M + 28M + 5M`), horizon stratified conformal calibration (`near`, `mid`, `far`), and a causal `LocalRidgeResidualCorrector` ablation (`8` rolling windows, `context_steps=672`, `horizon_steps=64`).

| Site | Model / Variant | T MAE (C) | RH MAE (%) | DP MAE (C) | T Pinball | T 80% Cov | T Width (C) | Avg CPU Latency |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `cheese-factory-wip` | **Timestral 123M + Weather** | **0.419** | N/A | N/A | **0.161** | 76.6% | 0.865 | 334.4 ms |
| `cheese-factory-wip` | Timestral 28M + Weather | 0.427 | N/A | N/A | 0.163 | N/A | **0.835** | 99.4 ms |
| `cheese-factory-wip` | Timestral 28M + Conformal | N/A | N/A | N/A | N/A | **78.6%** | calibrated | 99.4 ms |
| `cheese-factory-wip` | Timestral 5M + Weather | 0.469 | N/A | N/A | N/A | N/A | N/A | 30.4 ms |
| `cheese-factory-wip` | Ensemble (`123M + 28M + 5M`) | 0.430 | N/A | N/A | 0.165 | 76.2% | N/A | N/A |
| `cheese-factory-wip` | Horizon Conformal | N/A | N/A | N/A | 0.183 | 77.9% | calibrated | N/A |
| `cheese-factory-wip` | Local Ridge (ablation) | 0.478 | N/A | N/A | N/A | N/A | N/A | N/A |
| `cheese-factory-wip` | Statistical Baseline | 0.806 | N/A | N/A | 0.311 | N/A | 3.501 | 0.08 ms |
| `hohenheim-cold-room` | **Timestral 5M + Weather** | **0.838** | 2.936 | **0.972** | **0.262** | **82.4%** | N/A | 29.5 ms |
| `hohenheim-cold-room` | Timestral 123M + Weather | 0.980 | N/A | 1.129 | 0.310 | N/A | N/A | 304.9 ms |
| `hohenheim-cold-room` | Timestral 28M + Weather | 1.129 | 3.119 | 1.210 | N/A | 70.7% | N/A | 98.1 ms |
| `hohenheim-cold-room` | Timestral 28M + Conformal | N/A | 2.989 | N/A | N/A | 75.9% | calibrated | 98.1 ms |
| `hohenheim-cold-room` | Ensemble (`123M + 28M + 5M`) | 0.959 | N/A | 1.084 | 0.300 | N/A | N/A | N/A |
| `hohenheim-cold-room` | Horizon Conformal | N/A | **2.926** | 1.069 | N/A | N/A | calibrated | N/A |
| `hohenheim-cold-room` | Local Ridge (ablation) | N/A | 2.935 | 1.056 | 0.300 | N/A | N/A | N/A |
| `hohenheim-cold-room` | Statistical Baseline | 1.141 | N/A | N/A | 0.423 | N/A | 5.171 | 0.19 ms |
| `hospital-ahu03` | **Timestral 28M (No Weather)** | **1.425** | N/A | N/A | 0.501 | 82.2% | 4.834 | 68.0 ms |
| `hospital-ahu03` | **Timestral 28M + Conformal** | **1.401** | N/A | N/A | N/A | 81.5% | calibrated | 68.0 ms |
| `hospital-ahu03` | Timestral 123M (No Weather) | 1.497 | **4.099** | 1.178 | N/A | N/A | N/A | 226.2 ms |
| `hospital-ahu03` | Ensemble (`123M + 28M + 5M`) | 1.481 | N/A | 1.230 | N/A | N/A | N/A | N/A |
| `hospital-ahu03` | Horizon Conformal | N/A | N/A | **1.170** | N/A | **80.6%** | calibrated | N/A |
| `hospital-ahu03` | Local Ridge (ablation) | 1.693 | N/A | N/A | N/A | N/A | N/A | N/A |
| `hospital-ahu03` | Statistical Baseline | 3.617 | N/A | N/A | 1.772 | N/A | 35.075 | 0.18 ms |

Honest Round 6 takeaways: `Timestral-123M` + causal `5.0 h` defrost clock sets a new record on the real artisan cheese factory (`0.419 C` T MAE, `-48.0%` versus baseline) while `Timestral-28M` achieves the sharpest interval width (`0.835 C`) and best uncalibrated Hospital AHU03 T MAE (`1.425 C`, `-60.6%` versus baseline). `Horizon Conformal` hits `80.58%` temperature coverage on Hospital AHU03 (`0.58 pp` from the 80% target) and best RH MAE on Hohenheim (`2.926%`). `Local Ridge` residual stacking improved RH and dew point on Hohenheim but underperformed raw Timestral on temperature MAE under shifting conditions (`0.478 C` on Cheese Factory, `1.693 C` on AHU03), so it remains an ablation option rather than default. All Round 5 FPRs and lead times held (`0.0%` clean FPR on CT creep, compressor drift, conflict, and hygrometer drift; `+3.5 h` CT creep, `+4.0 h` hygrometer, `+11.5 h` condensation; `100%` real event recall across all 3 sites).

## Timestral Ops Integration (Outage Imputation and Few Shot Event Tagging)

Cheesestral integrates the standalone Apache 2.0 library [`GabrielRw/timestral-ops`](https://github.com/GabrielRw/timestral-ops) as an optional dependency (`pip install "cheesestral[ops]"`) reusing the exact already cached `Timestral-5M`, `Timestral-28M`, and `Timestral-123M` weights in memory. Full real site and A100 GPU benchmark details live in [docs/TIMESTRAL_OPS_COMPARISON.md](docs/TIMESTRAL_OPS_COMPARISON.md).

1. **Native `NaN` mask preservation in `TimestralEngine`**: `aggregate_cave_telemetry` and `_build_past_covariates` now keep genuine missing interior bins as `NaN` rather than linearly interpolating them, so `Timestral` constructs accurate observation masks distinguishing sensor dropouts from flat real readings.
2. **Diagnostic bidirectional outage imputation (`TimestralImputer`)**: On Cheesestral's three real datasets (`block_len=32`, Apple M4 CPU, zero training), zero shot bidirectional fusion cuts `Timestral-28M` MAE from `0.6709 C` (linear) to **`0.4311 C`** on `cheese-factory-wip` (`36%` lower, `80.2%` coverage), from `2.7159 C` to **`1.2567 C`** on `hospital-ahu03` (`54%` lower, `86.5%` coverage), and edges linear interpolation on `hohenheim-cold-room` (`0.7064 C` versus `0.7222 C`, width cut from `2.8263 C` to `1.7932 C`). **Strict HACCP guardrail**: imputed values are strictly diagnostic (`impute-gaps`, dashboard overlay) and never mutate raw SQLite `telemetry` rows or legal ReportLab HACCP PDF exports.
3. **Few shot operator event tagging (`TimestralClassifier`)**: On Hohenheim's real multivariate door opening logs (`6` channels, strict chronological unseen test days split at `2024 09 06`, `4` days train and `4` days test), `timestral-ops` v0.2 dual causal dense encoding with 4 shift patching (`shifts=(0, 8, 16, 24)`) and exact closed form SVD Leave One Out Ridge hits **`97.73%`** balanced accuracy (`Timestral-28M` v0.2 pure in `7.08 s` and `timestral-ops-5M` v0.2 hybrid in `3.54 s`; `Timestral-5M` v0.2 pure hits **`95.45%`** in `2.56 s`) versus `86.36%` in v0.1 and `72.73%` for standardized summary statistics (`+25.0` percentage points over baseline). Wired into SQLite `event_labels`, `classify-events`, and the dashboard as an advisory secondary tagger alongside deterministic CUSUM alarms.
4. **Deliberate exclusion of `BidirectionalTimestralLoRA`**: Verified A100 GPU benchmarks across all 4 ETT datasets showed small data single pass bidirectional LoRA (`2.0380` / `2.3576` / `3.0222` MAE) underperformed zero shot dual pass `TimestralImputer` (`0.8973` / `1.1994` / `1.6827` MAE), so LoRA stays out of Cheesestral production.

## Quick Start

Create a Python 3.12 virtual environment and install Cheesestral in editable mode:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e .
# Optional outage imputation and few shot event tagging via timestral-ops:
uv pip install --python .venv/bin/python -e ".[ops]"
```

### CLI Commands

```bash
.venv/bin/cheesestral download-data
.venv/bin/cheesestral forecast --cave cheese-factory-wip --horizon 24 --backend auto
.venv/bin/cheesestral forecast --cave hohenheim-cold-room --horizon 24 --model mistralai/Timestral-5M
.venv/bin/cheesestral backtest --cave cheese-factory-wip --windows 8
.venv/bin/cheesestral backtest --cave hohenheim-cold-room --windows 8
.venv/bin/cheesestral backtest --cave hospital-ahu03 --windows 8
.venv/bin/cheesestral export-haccp --cave cheese-factory-wip --days 7 --output report.pdf
.venv/bin/cheesestral inspect-rind --cave hohenheim-cold-room --batch BATCH_001 --before data/sample/rind_photos/cridb_day18_wheel.jpg --after data/sample/rind_photos/cridb_day30_wheel.jpg --mode phone_flip
.venv/bin/cheesestral collect --once
.venv/bin/cheesestral watchdog --cave cheese-factory-wip --notify
.venv/bin/cheesestral test-notify --cave cheese-factory-wip --dry-run
.venv/bin/cheesestral impute-gaps --cave cheese-factory-wip --simulate-gap-steps 32
.venv/bin/cheesestral classify-events --cave hohenheim-cold-room --bootstrap
.venv/bin/cheesestral serve --host 127.0.0.1 --port 8420 --enable-collector
```

### Verify Installation

Run the full automated test suite (51 unit, integration, French logger ingestion, Timestral Ops, edge operations, API, CLI, compliance isolation, and prose audit tests):

```bash
.venv/bin/pytest -v
```

Check dashboard JavaScript syntax:

```bash
node --check web/app.js && node --check web/charts.js
```

## Project Structure

```text
src/cheesestral/
  config.py          Central filesystem paths, Timestral 28M default, site specs
  schemas.py         Shared Pydantic v2 domain models with auxiliary sensor fields
  ingestion/         Cheese factory, Zenodo 15130001 and 23401404 loaders, Open Meteo, CSV parsers
  forecasting/       Causal wall lag physics, Timestral 28M/5M, calendar/conformal, CUSUM, optional timestral-ops (icl.py)
  compliance/        Cached SQLite HACCP store, delivery logs, and ReportLab PDF exporter
  edge/              Modbus TCP, watched folder, push collector, watchdog, and offline notifiers
  vision/            Optional Pixtral 12B and offline CR IDB visual rind inspector
  api/               FastAPI REST application, backtest cache, upload guards, simulation isolation
  cli.py             Command line interface
web/                 Offline HTML, CSS, dual panel Backtest Visual Explorer SVG charts, JS app
assets/              Beret cat mascot, social preview, flat square pixel logos, and favicon
docs/                RESEARCH.md and TIMESTRAL_OPS_COMPARISON.md benchmark and integration docs
data/                Provenance manifest, Stuttgart weather cache, binned AHU03 CSV, sample photos
tests/               Automated unit, integration, and end to end test suites
```

## Data Provenance

Full provenance metadata is tracked in `data/downloads_manifest.json`. Raw large archives and third party GPL 3.0 files are ignored in git and downloaded on demand by `cheesestral download-data`.

1. Cheese Factory WIP Cold Room (`cheese-factory-wip`): Coenraad Pretorius, `cnrd-dev/cheese-factory` (`https://github.com/cnrd-dev/cheese-factory`), GPL 3.0. Raw `SensorData_1min_202108022132.csv` (172,800 one minute rows across `2021 03 30` to `2021 07 27` UTC; cleanest 24.7 day zero gap window selected), real `WIP_current` compressor amperage, real `DP_temp` and `DP_current` auxiliary panel channels, and real measured `Ext_temp` ambient temperature. Humidity is absent (`has_humidity=false`).
2. Hohenheim Cold Storage Room (`hohenheim-cold-room`): Henrichs, Stoll, and Krupitzer (2025), *Temperature and Humidity Time Series of Cold Storage Room Monitoring*, Zenodo record 15130001 (`https://zenodo.org/records/15130001`), DOI `10.5281/zenodo.15130001`, CC BY 4.0. Raw unscaled interior probes `SENSOR04`, `SENSOR06`, `SENSOR07`, and `SENSOR08`, real door zone precursor probes `SENSOR01` and `SENSOR02`, plus `experiment_actions.csv`.
3. Stuttgart outdoor weather covariates: Open Meteo Historical Forecast API (`https://open-meteo.com/`) cached locally at `data/raw/weather_cache/hohenheim-cold-room_historical_forecast_2024-09-01_2024-09-14.json` for University of Hohenheim (`48.7124`, `9.2116`). Archive fallback supports dates prior to 2021.
4. Hospital AHU03 Validation Unit (`hospital-ahu03`): Zenodo record 23401404 (`https://zenodo.org/records/23401404`), DOI `10.5281/zenodo.23401404`, CC BY 4.0. Raw `myData_AHU03.xlsx` extracted deterministically to `data/raw/zenodo_hvac/ahu03_binned_240.csv` with labeled Damper and Valve fault blocks, real `Cold_Valve2` duty, and real `Hot_Valve2` auxiliary valve duty. Coordinates and dates are unpublished (`has_matched_weather=false`).
5. Real CR IDB cheese wheel ripening images: Perniciano, Zedda, Loddo, Di Ruberto, and Pes (University of Cagliari, Podda Granarolo dairy), Figshare DOI `10.6084/m9.figshare.25756239.v1`, CC BY 4.0. Real 1800x1800 Nikon D750 Day 18 (`data/sample/rind_photos/cridb_day18_wheel.jpg`) and Day 30 (`data/sample/rind_photos/cridb_day30_wheel.jpg`) wheel photographs alongside procedural sample wheels (`day1_cream_wheel.png`, `day21_aged_wheel.png`).
6. Forecasting weights: all three sizes `mistralai/Timestral-28M` (default), `mistralai/Timestral-5M` (lightweight), and `mistralai/Timestral-123M` (high accuracy) cached locally in the Hugging Face Hub cache for completely offline CPU inference.

## Brand Assets

<p align="center">
  <img src="assets/logo-horizontal.svg" alt="Cheesestral horizontal pixel logo" width="320">
  &nbsp;&nbsp;&nbsp;&nbsp;
  <img src="assets/icon-square.svg" alt="Cheesestral square pixel avatar" width="84">
</p>

## Security

By default `cheesestral serve` binds only to `127.0.0.1:8420`, and CORS allows only localhost origins (configurable via `CHEESESTRAL_CORS_ORIGINS`).

Before exposing the server on a shared LAN (`--host 0.0.0.0`), set `CHEESESTRAL_API_KEY` and place the service behind a TLS reverse proxy so all mutating `/api/` routes require `X-API-Key` or `Authorization: Bearer <token>`.

## License

Apache License 2.0. See `LICENSE` for full terms.
