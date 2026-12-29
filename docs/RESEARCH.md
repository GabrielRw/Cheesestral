# Cheesestral Research Notes and Methodology

Cheesestral is an open source cheese cave and cold storage intelligence engine built on Mistral AI open weight models. It combines **Mistral Timestral** (core time series forecasting for climate stability, equipment drift, and compliance logging) with an **optional Pixtral 12B addon** (comparative visual rind and aging log inspection).

The core design principle is practical realism: in the *value split* between time series forecasting and visual inspection (not an uptime ceiling), roughly 90% of real creamery value comes from reliable environmental monitoring, upstream electrical diagnostics, early equipment failure warnings, and automated food safety records, running locally on site without cloud dependency.

## 1. Where Real Datasets Were Found and Audited

No large public dataset currently combines multiweek commercial cheese cave logs with labeled rind contamination photos. To build and backtest Cheesestral honestly today, every proxy and domain dataset was audited for real provenance, zero amplitude fabrication, and clear labeling of missing channels.

### A. Climate, Cold Storage, and HVAC Fault Time Series (for Timestral)

Physically, a cheese aging cave behaves like a tightly controlled, high humidity cold storage room. Three genuinely independent real world datasets are integrated into Cheesestral today:

1. **Artisan Cheese Factory WIP Cold Room (`cnrd-dev/cheese-factory`, GPL 3.0)**: Real 1 minute IoT cold room logs (`SensorData_1min_202108022132.csv`, 172,800 rows from `2021 03 30` to `2021 07 27` UTC) contributed by Coenraad Pretorius. Captures `WIP_temp`, `WIP_current`, `DP_temp`, `DP_current`, and measured exterior `Ext_temp`, including real automatic defrost spikes. Relative humidity is absent (`has_humidity=false`) and is never fabricated.
2. **Hohenheim Cold Storage Room Monitoring (Zenodo `15130001`, CC BY 4.0)**: Henrichs, Stoll, and Krupitzer (2025). Multi sensor DHT22 temperature and humidity logs from an active cold storage room at University of Hohenheim (`48.7124`, `9.2116`), Stuttgart, Germany, paired with `experiment_actions.csv` door opening logs. Interior probes `SENSOR04`, `SENSOR06`, `SENSOR07`, and `SENSOR08` remain raw and unscaled; door zone probes `SENSOR01` and `SENSOR02` supply real ingress precursor covariates.
3. **Hospital AHU03 HVAC Fault Dataset (Zenodo `23401404`, CC BY 4.0)**: Aghili and Monirvaghefi. Real operational air handling unit telemetry (`myData_AHU03.xlsx`, 284,041 samples binned into 1,184 clean steps with 15 Modbus glitch rows filtered as `NaN`). Exposes real `Fresh_Temp2`, `Fresh_Hum2`, `Supply_Air_Hum2`, `Cold_Valve2`, `Hot_Valve2`, and labeled `damper_fault` and `valve_fault` blocks. Coordinates and calendar dates are unpublished (`has_matched_weather=false`).

Direct Zenodo queries for `"cheese ripening" dataset`, `"cold storage" temperature humidity csv`, and `"cheese" "temperature" "humidity" csv` confirmed that Zenodo currently hosts cheese academic PDFs, microbiome tables, and climate papers rather than open ripening cave temperature and humidity CSV time series.

Other useful public sources identified during research:

* Mendeley Data and Kaggle HVAC anomaly logs (2019 to 2021 operational fault logs).
* Mendeley Data IoT Cold Storage Monitoring Datasets (temperature, humidity, and CO2 schemas).
* `MarijnKoesen/dryingcab` (ESP8266 and Arduino curing fridge DHT22 logging).
* `sandervandevelde/AZ220-training-for-Azure-Digital-Twins-Extended` (multi cave digital twin schema).

### B. External Weather Covariates (Known Future Inputs)

* **Open Meteo Archive API** (`https://archive-api.open-meteo.com/v1/archive`): Free for noncommercial use with no API key required. Provides hourly `temperature_2m`, `relative_humidity_2m`, and `shortwave_radiation` back to 1940.
* **Open Meteo Historical Forecast API** (`https://historical-forecast-api.open-meteo.com/v1/forecast`): Provides archived past weather model forecasts (from roughly 2021 onward) containing realistic forecast errors. Always use archived forecasts rather than final observed reanalysis when backtesting known future covariates so accuracy metrics do not leak future information.

### C. Cheese and Mold Vision Datasets (for the Optional Pixtral Addon)

* **CR IDB (Cheese Ripeness Image Data Base)**: Figshare DOI `10.6084/m9.figshare.25756239.v1` (CC BY 4.0), University of Cagliari and Podda Granarolo dairy. Real 1800x1800 Nikon D750 wheel photographs across ripening days. Cheesestral bundles real Day 18 (`cridb_day18_wheel.jpg`) and Day 30 (`cridb_day30_wheel.jpg`) wheels for offline comparison.
* **NawanolT/Bread Mold Datasets (GitHub)** and **ToxiFruit (Zenodo and Kaggle)**: Macroscopic and microscopic food spoilage proxies.
* **Roboflow Universe**: Community annotated bounding box datasets for mold and food quality inspection.

Important limitation: No public dataset currently distinguishes desirable cheese molds (such as *Penicillium candidum* or *Geotrichum*) from unwanted cave contaminants (such as wild hairy *Mucor* or black spot defects). Public mold datasets and automated surface change scores remain strictly proof of concept benchmarks for routine visual aging logs and staff training, not production affinage grading.

### D. Path to Real Creamery Data

1. Start with digital forward home and nano cheesemakers (such as `r/cheesemaking`) running converted wine fridge caves with Govee or Inkbird loggers exporting CSV files.
2. Approach 3 to 5 local artisan creameries or cheese shops offering automatic compliance logs and early cooling failure alerts rather than abstract AI reports. Because creameries operate year round, real cave validation takes weeks rather than waiting a full season.

## 2. Mistral Timestral Architecture and On Site Benefits

Timestral (`mistralai/timestral` on Hugging Face and GitHub) is Mistral AI's open weight family of time series foundation models built for zero shot multivariate probabilistic forecasting:

* **Available sizes**: 5M, 28M, 123M, and 209M parameters sharing one architecture and training recipe. Cheesestral caches both `mistralai/Timestral-28M` (default) and `mistralai/Timestral-5M` (lightweight) locally for offline CPU inference.
* **Long context**: Up to 32,768 timesteps, holding weeks or months of fine grained cellar telemetry in a single forward pass.
* **Decoupled Horizon Forecasting (DHF)**: Separates forecast tokens from causally encoded context for accurate multi step predictions without masking history.
* **Native covariate support**: Accepts past only metrics (multi probe spreads, real motor current, door zone delta) alongside known future covariates (Open Meteo weather forecasts and cyclical calendar features).
* **Probabilistic outputs (21 native quantiles)**: Exposes P10, P50, and P90 intervals directly, allowing risk aware alerting without unnecessary alarm fatigue.
* **Zero shot deployment**: Runs immediately on a new cave or sensor layout via PyTorch, NumPy, and safetensors with no domain retraining.

Core tasks powered by Timestral on site:

1. Early compressor and cooling drift detection (CUSUM on 24h lagged diurnal residuals plus 18h local slope and P90 exceedance).
2. Cooling versus humidifier conflict detection (fast 5h anti phase hunting oscillation index plus sustained variance check).
3. Condensation and dew point risk forecasting (direct 3 target dew point quantiles versus lagged wall thermal model `wall_thermal_factor` and `wall_thermal_lag_hours`).
4. Hygrometer sensor drift detection (commissioning baseline offset removal plus two sided CUSUM against sibling median).
5. Automated HACCP and FSMA compliance logging (audit ready local SQLite archive and ReportLab PDF summaries).

Why on site CPU execution matters:

* Offline resilience in rural cellars, mountain caves, and thick walled basements during ISP outages.
* Zero recurring cloud inference bills on continuous 24/7 sensor streams.
* Low latency local alerting (26 ms to 95 ms per multivariate forecast on commodity CPU).
* Complete data privacy and ownership of proprietary affinage schedules and batch histories.

## 3. Optional Pixtral 12B Visual Rind and Aging Log

Mounting a camera above every cheese wheel is unrealistic in commercial caves (wooden racks typically allow only 15 to 30 cm vertical clearance, salt and 90% RH ammonia air fog or corrode optics, and dozens of fixtures complicate sanitation audits).

Cheesestral supports three practical setups:

1. **One or two waterproof IP67 sentinel cameras**: Aimed strictly at the cave's known canary zone nearest the humidifier mist or cooling evaporator.
2. **Paired phone snapshots during normal flipping**: Workers snap a quick reference photo during routine turning or brushing; Pixtral compares Day 1 versus Day N side by side tied directly to Timestral climate curves.
3. **Robot mounted single camera (large facilities only)**: Attaches one camera to automated brushing and turning robots with zero rack clutter.

Providers supported:

* `local_openai`: On premises vLLM or Ollama OpenAI compatible server running `mistralai/Pixtral-12B-2409`.
* `mistral_api`: On demand calls to Mistral API with `MISTRAL_API_KEY`.
* `offline_cv`: Deterministic Pillow and NumPy comparative fallback measuring RGB color shift, relative dark spot coverage, edge roughness delta, and moisture sheen delta with zero network access.

## 4. Scientific Integrity Iteration Log

The codebase evolved through four rigorous engineering and audit rounds:

* **Round 1 (End to end prototype)**: Built full local stack with Zenodo `15130001`, Open Meteo covariates, `Timestral-5M`, SQLite HACCP store, ReportLab PDF export, optional Pixtral addon, FastAPI server, CLI, and offline Swiss precision dashboard.
* **Round 2 (Data and scientific integrity audit)**: Removed amplitude damping and fabricated actuator proxies; matched Stuttgart coordinates (`48.7124`, `9.2116`) to Hohenheim; added independent Zenodo `23401404` (`hospital-ahu03`); switched to direct 3 target multivariate dew point forecasting (`dp <= temp`); replaced instantaneous wall U factor with lagged `wall_thermal_factor`; cached `Timestral-28M`; isolated simulated preview alerts from legal HACCP records; added DDL caching, indexed SQL KPIs, incident deduplication, upload size caps, and Pillow image verification.
* **Round 3 (Real cheese datasets and Backtest Visual Explorer)**: Discovered and ingested real artisan cheese factory telemetry (`cheese-factory-wip`, `cnrd-dev/cheese-factory`, honest `has_humidity=false`) and real CR IDB ripening wheels (Day 18 versus Day 30). Added per window `window_traces` and a dual panel offline SVG `Backtest Visual Explorer` (single window fans, miss diamonds, signed residual bars, and stitched multi window ribbons).
* **Round 4 (Accuracy, calibration, and early warning upgrades)**: Switched default to `mistralai/Timestral-28M`; increased backtest context from `192` to `672` steps; added cyclical calendar `known_covariates`; wired real auxiliary channels (`DP_temp`, `DP_current`, Hohenheim door probes `SENSOR01` and `SENSOR02`, AHU03 `Hot_Valve2`); added causal online split conformal calibration; replaced slow pairwise slopes with CUSUM + 18h slope drift detection, commissioning offset removal on hygrometers, fast 5h anti phase hunting index, and dual valve actuator mismatch scoring.
* **Round 5 (Field reliability, edge ingestion, CT diagnostics, and offline alerting)**: Added `src/cheesestral/edge/` (`ModbusTcpReader`, `WatchedFolderCollector`, `ingest_push_readings`, optional `MqttSubscriberAdapter`, `EdgeCollectorDaemon`, stale sensor and gateway watchdog with auto recovery, and `AlertDispatcher` covering `LocalRelayChannel`, pure Python AT command `GsmSmsChannel`, `SmtpEmailChannel`, and `WebhookChannel` with hard blocking of simulated alerts, cooldown suppression, quiet hours with critical bypass, and unacknowledged escalation). Added real CT clamp `compressor_amps` ingestion (`WIP_current` on `cheese-factory-wip`) and `detect_compressor_current_anomaly` catching dead compressors (`0.0 A`), overcurrent, and sustained amperage creep with verified `+3.5 h` pre breach lead time and `0.0%` clean FPR across both 4 and 8 rolling windows. Expanded CLI with `collect`, `watchdog`, `test-notify`, and `serve --enable-collector`.
* **Round 6 (`Timestral-123M`, causal defrost clock, and horizon conformal calibration)**: Cached `mistralai/Timestral-123M` locally (`210.4 ms` offline load, `66.7 ms` warm CPU baseline call); extracted real `Frost2` (`aux_temp_c`, mean `-4.712 C`) and `Fresh_Damper2` channels from `myData_AHU03.xlsx`; added strictly causal periodic cycle detection (`detect_causal_equipment_cycle`, recovering the `5.0 h` defrost clock with `rel_iqr=0.000` on `cheese-factory-wip`); winsorized auxiliary covariates (`Q02` to `Q98`); added multi scale ensembling (`123M + 28M + 5M`), horizon stratified causal split conformal calibration (`near`, `mid`, `far`), and an optional `LocalRidgeResidualCorrector` ablation. All **42 / 42** tests pass.

### Summary of Verified Round 6 Highlights (8 Rolling Windows, `ctx=672`, `horizon=64`)

1. `cheese-factory-wip`: `Timestral-123M` + Weather + causal `5.0 h` defrost clock hit record **`0.419 C` T MAE** (`-48.0%` vs Baseline `0.806 C`, Pinball `0.161`, `334.4 ms`); `Timestral-28M` achieved sharpest 80% width (`0.835 C`, `99.4 ms`); clean FPR `0.0%` on CT creep and compressor drift; `+3.5 h` pre breach lead time; `8 / 8` defrost recall.
2. `hohenheim-cold-room`: `Timestral-5M` + Weather achieved **`0.838 C` T MAE** and **`0.972 C` DP MAE** (`82.4%` coverage, `29.5 ms`); `Ensemble (123M + 28M + 5M)` hit `0.959 C` T MAE; `Horizon Conformal` achieved best RH MAE (`2.926%`); `Local Ridge` helped RH (`2.935%`) and DP (`1.056 C`); clean FPR `0.0%` on drift, conflict, and hygrometer; `8 / 8` door opening recall.
3. `hospital-ahu03`: `Timestral-28M` achieved **`1.425 C` T MAE** (`-60.6%` vs Baseline `3.617 C`, `68.0 ms`), `28M + Conformal` hit **`1.401 C`**, `Timestral-123M` achieved best RH MAE (`4.099%`), and `Horizon Conformal` hit **`80.58%` T coverage** (`0.58 pp` from target) and **`1.170 C` DP MAE**; real fault recall `2 / 2 (100.0%)`.
4. Honest ablation result: `Local Ridge` residual stacking degraded temperature MAE under shifting short windows (`0.478 C` on Cheese Factory, `1.693 C` on AHU03), so it remains an optional ablation rather than default.

### Summary of Verified Round 4 Gains (8 Rolling Windows, `horizon=64`)

| Site | Primary Model | Round 3 T MAE | Round 4 T MAE | Key Integrity / Operational Win |
| :--- | :--- | :--- | :--- | :--- |
| `cheese-factory-wip` | `Timestral-28M` + `Ext_temp` | 0.485 C | 0.430 C | 2x sharper interval width (`0.864 C`), `0.0%` FPR, `8 / 8` defrost recall |
| `hohenheim-cold-room` | `Timestral-5M` + Weather | 1.170 C | 0.837 C | `hygrometer_drift` FPR `87.5%` to `0.0%`, lead time `-1.0 h` to `+4.0 h` |
| `hospital-ahu03` | `Timestral-28M` (No Weather) | 1.666 C | 1.430 C | Conformal 80% coverage `80.8%`, real fault recall `1 / 2` to `2 / 2` (`100%`) |

## 5. Production Readiness Roadmap

Cheesestral is ready today for open source showcase and local benchmarking, roughly 3 to 5 days from a supervised creamery shadow pilot, and roughly 2 to 3 weeks from unattended 24/7 commercial cave protection. Five concrete engineering milestones close that gap:

1. **Live sensor ingestion daemon (implemented in Round 5)**: Background `EdgeCollectorDaemon` supporting pure Python `ModbusTcpReader`, `WatchedFolderCollector`, HTTP `POST /api/caves/{cave_id}/telemetry/push`, optional `MqttSubscriberAdapter`, plus stale sensor and gateway watchdog auto recovery.
2. **Real outbound alerting (implemented in Round 5)**: `AlertDispatcher` supporting `SmtpEmailChannel`, `WebhookChannel` (ntfy, Pushover, Slack), pure Python AT command `GsmSmsChannel`, and `LocalRelayChannel` (GPIO, sysfs, dry run) with hard simulation blocking, cooldowns, quiet hours (critical bypass), and escalation.
3. **Operator identity and immutable audit trail**: Local user PIN login recording operator signoff on HACCP acknowledgments, append only hash chained audit records, locked LAN CORS origins, and automated daily SQLite backups.
4. **Reproducible edge packaging**: Pinned dependency lockfile (including exact `timestral` commit hash), Docker image, `systemd` service unit with auto restart, and a cave setpoint configuration UI.
5. **14 day shadow cave pilot**: Run alongside existing thermometers and paper clipboards inside a real 85% to 95% RH cellar to calibrate false positive rates on routine defrost cycles and wheel turning before enabling overnight alerts.

## Round 7: Timestral Ops Integration

Integrated the standalone Apache 2.0 extension library [`GabrielRw/timestral-ops`](https://github.com/GabrielRw/timestral-ops) as an optional dependency (`cheesestral[ops]`) based on verified local M4 CPU and A100 GPU comparisons documented in [TIMESTRAL_OPS_COMPARISON.md](TIMESTRAL_OPS_COMPARISON.md):

1. **Native `NaN` preservation**: `aggregate_cave_telemetry` and `TimestralEngine._build_past_covariates` keep genuinely unobserved bins as `NaN` so `Timestral` builds faithful observation masks without treating linear interpolations as measured data.
2. **Diagnostic outage gap imputation (`TimestralImputer`)**: Reuses the cached `TimestralForecaster` instance to reconstruct missing spans probabilistically (`P10`, `P50`, `P90`). Verified `36%` lower MAE versus linear interpolation on `cheese-factory-wip` (`0.4311 C` versus `0.6709 C`), `54%` lower on `hospital-ahu03` (`1.2567 C` versus `2.7159 C`), and tighter intervals on `hohenheim-cold-room` (`0.7064 C` versus `0.7222 C`). Kept strictly read only outside SQLite `telemetry` and ReportLab HACCP PDF exports.
3. **Few shot operator event tagging (`TimestralClassifier`)**: Reuses the cached `TimestralModel` backbone with deterministic random 1D convolutions and exact SVD Leave One Out Ridge over a dedicated SQLite `event_labels` table. Verified `86.36%` balanced accuracy versus `72.73%` summary stats baseline on chronological Hohenheim door opening logs in `0.10` to `0.18 s` on CPU. Serves strictly as an advisory tagger alongside deterministic CUSUM detectors.
4. **Excluded `BidirectionalTimestralLoRA`**: Small data A100 ETT benchmarks (`2.0380` to `3.0222` MAE) lost decisively to zero shot dual pass `TimestralImputer` (`0.8973` to `1.6827` MAE), so LoRA is deliberately excluded from production.
