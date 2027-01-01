/* Cheesestral offline dashboard client */
(function () {
  "use strict";

  const state = {
    health: null,
    caves: [],
    currentCaveId: null,
    telemetrySeries: [],
    sensors: [],
    weatherSeries: [],
    forecast: null,
    lastForecastAt: null,
    nextForecastAt: null,
    autoForecastIntervalSec: 3600,
    autoForecastTimer: null,
    autoCountdownTimer: null,
    forecastInFlight: false,
    alerts: [],
    simulatedForecast: false,
    simulatedAlerts: [],
    alertFilter: "all",
    metric: "temperature",
    historyHours: 48,
    horizonHours: 24,
    lang: "en",
    useWeatherCovariates: true,
    showWeather: true,
    scenario: "none",
    backend: "auto",
    backtestReport: null,
    btWindow: "1",
    btMetric: "temperature",
    activeView: "monitor",
    btShowBaseline: true,
    btShow28m: true,
    btShowMisses: true,
    rindAudits: [],
    selectedAuditId: null,
    edgeStatus: null,
    edgeDeliveries: [],
    iclStatus: null,
    iclReport: null,
    iclLabels: [],
    iclClassification: null,
  };

  const CATEGORY_LABELS = {
    compressor_drift: "Compressor Drift",
    compressor_current_anomaly: "Compressor Current Anomaly",
    cooling_humidifier_conflict: "Cooling versus Humidifier Conflict",
    condensation_risk: "Condensation Risk",
    hygrometer_drift: "Hygrometer Sensor Drift",
    threshold_excursion: "Threshold Excursion",
    sensor_offline: "Sensor Offline",
    gateway_offline: "Gateway Offline",
  };

  const CHANNEL_LABELS = {
    local_relay: "Local Buzzer Relay",
    gsm_sms: "USB GSM SMS Modem",
    smtp: "SMTP Email",
    webhook: "Webhook / ntfy",
  };

  const CAMERA_MODE_LABELS = {
    sentinel_camera: "IP67 Sentinel Camera",
    phone_flip: "Phone Flip Snapshot",
    robot_arm: "Robot Arm Camera",
  };

  const PROVIDER_LABELS = {
    local_openai: "Local Pixtral 12B",
    mistral_api: "Mistral API Pixtral 12B",
    offline_cv: "Offline CV Analysis",
  };

  const I18N = {
    en: {
      site_label: "Site",
      export_pdf: "Export HACCP PDF",
      workspace: "Workspace",
      nav_monitor: "Monitor",
      nav_backtest: "Backtest",
      nav_new: "New",
      nav_edge: "Hardware and Edge",
      kpi_temp: "Temperature",
      kpi_rh: "Relative Humidity",
      kpi_dew: "Dew Point and Margin",
      kpi_alerts: "Active Alerts",
      kpi_open: "open",
      kpi_model: "Model Engine",
      forecast_title: "Probabilistic forecast.",
      metric_label: "Metric",
      metric_temp: "Temperature",
      metric_rh: "Humidity",
      metric_dew: "Dew Point",
      history_label: "History",
      history_all: "All",
      horizon_label: "Horizon",
      advanced_btn: "Advanced",
      run_forecast_btn: "Run Forecast",
      run_timestral_btn: "Run Timestral Forecast",
      running_forecast: "Running Forecast",
      leg_history: "History",
      leg_p50: "P50 Forecast",
      leg_band: "P10 to P90 Band",
      leg_target: "Target Spec",
      leg_weather: "Outdoor Temp",
      sensors_title: "Sensors.",
      import_header_btn: "Import Logger File",
      dropzone_title: "Drop Testo, JRI, ELPRO, Carel, Govee, Inkbird CSV or Excel XLSX",
      dropzone_sub: "Click to browse local logger exports. Runs 100% offline.",
      format_label: "Format",
      fmt_auto: "Auto Detect (Testo, JRI, ELPRO, Carel, Govee, XLSX)",
      import_submit_btn: "Import File",
      alerts_title: "Alerts and HACCP log.",
      filter_all: "All",
      filter_open: "Open",
      bt_title: "Backtest.",
      bt_subtitle: "Past predictions overlaid against actual measured data.",
      bt_windows_label: "Windows",
      run_bt_btn: "Run Backtest",
      ops_subtitle: "Diagnostic gap reconstruction and event tagging using cached weights.",
      ops_outage_title: "Outage Reconstruction",
      ops_scan_btn: "Scan Real Dropouts",
      ops_demo_btn: "Preview 8h Outage Demo",
      ops_empty: "Click Preview 8h Outage Demo or Scan Real Dropouts.",
      ops_disclaimer: "Diagnostic only. Raw SQLite telemetry and HACCP PDF exports always keep real sensor gaps untouched.",
      ops_tagger_title: "Event Tagger",
      ops_seed_btn: "Seed Real Site Events",
      ops_classify_btn: "Classify Latest Window",
      ops_add_label: "Add custom event label",
      leg_measured: "Measured",
      leg_bidir: "Bidirectional P50",
      leg_p10_p90: "P10 to P90",
      leg_linear: "Linear",
      leg_truth: "Ground Truth",
      edge_title: "Hardware and edge.",
      edge_subtitle: "Local polling daemons, heartbeat watchdog, and offline alert channels.",
      footer_left: "Cheesestral offline monitor. Zero external cloud or CDN dependencies.",
      footer_right: "Powered by Mistral Timestral and optional Timestral Ops.",
      theme_dark: "Dark Mode",
      theme_light: "Light Mode",
      no_excursions: "No open excursions",
      chart_ops_title: "TEMPERATURE (°C) OUTAGE RECONSTRUCTION",
      spark_title: "CLASSIFIED WINDOW (32 STEPS)",
      sim_gap: "SIMULATED OUTAGE",
      real_gap: "SENSOR DROPOUT",
      missing_reading: "Missing reading",
      status_within: "Within Spec",
      status_risk: "P90 Excursion Risk",
      auto_updating: "Updating forecast",
      auto_sim: "Simulation preview",
      auto_every: "Auto every",
      auto_next: "Next in",
      auto_due: "Refreshing soon",
      refresh_title: "Refresh forecast now",
    },
    fr: {
      site_label: "Cave",
      export_pdf: "Exporter HACCP PDF",
      workspace: "Espace",
      nav_monitor: "Suivi",
      nav_backtest: "Validation",
      nav_new: "Nouveau",
      nav_edge: "Matériel et Capteurs",
      kpi_temp: "Température",
      kpi_rh: "Humidité Relative",
      kpi_dew: "Point de Rosée et Marge",
      kpi_alerts: "Alertes Actives",
      kpi_open: "ouvertes",
      kpi_model: "Moteur IA",
      forecast_title: "Prévision probabiliste.",
      metric_label: "Mesure",
      metric_temp: "Température",
      metric_rh: "Humidité",
      metric_dew: "Point de rosée",
      history_label: "Historique",
      history_all: "Tout",
      horizon_label: "Horizon",
      advanced_btn: "Avancé",
      run_forecast_btn: "Lancer la prévision",
      run_timestral_btn: "Lancer la prévision",
      running_forecast: "Calcul en cours",
      leg_history: "Historique",
      leg_p50: "Prévision P50",
      leg_band: "Bande P10 à P90",
      leg_target: "Consigne",
      leg_weather: "Temp. extérieure",
      sensors_title: "Sondes.",
      import_header_btn: "Importer un export",
      dropzone_title: "Déposer un fichier Testo, JRI, ELPRO, Carel, Govee ou Excel XLSX",
      dropzone_sub: "Cliquer pour choisir un export local. Traitement 100% hors ligne.",
      format_label: "Format",
      fmt_auto: "Détection auto (Testo, JRI, ELPRO, Carel, Govee, XLSX)",
      import_submit_btn: "Importer",
      alerts_title: "Alertes et registre HACCP.",
      filter_all: "Toutes",
      filter_open: "Ouvertes",
      bt_title: "Validation rétrospective.",
      bt_subtitle: "Prévisions passées comparées aux mesures réelles.",
      bt_windows_label: "Fenêtres",
      run_bt_btn: "Lancer la validation",
      ops_subtitle: "Reconstruction diagnostique de coupures et étiquetage en local.",
      ops_outage_title: "Reconstruction de coupures",
      ops_scan_btn: "Chercher des coupures",
      ops_demo_btn: "Démo coupure 8h",
      ops_empty: "Cliquer sur Démo coupure 8h ou Chercher des coupures.",
      ops_disclaimer: "Diagnostic uniquement. Les relevés SQLite et les PDF HACCP gardent les vraies coupures intactes.",
      ops_tagger_title: "Étiqueteur d'événements",
      ops_seed_btn: "Charger les événements",
      ops_classify_btn: "Classer la dernière fenêtre",
      ops_add_label: "Ajouter une étiquette",
      leg_measured: "Mesuré",
      leg_bidir: "P50 bidirectionnel",
      leg_p10_p90: "P10 à P90",
      leg_linear: "Linéaire",
      leg_truth: "Vérité terrain",
      edge_title: "Matériel et collecte.",
      edge_subtitle: "Collecte locale, surveillance des sondes et alertes hors ligne.",
      footer_left: "Cheesestral moniteur hors ligne. Zéro dépendance cloud ou CDN.",
      footer_right: "Propulsé par Mistral Timestral et Timestral Ops.",
      theme_dark: "Mode sombre",
      theme_light: "Mode clair",
      no_excursions: "Aucune alerte ouverte",
      chart_ops_title: "RECONSTRUCTION DE COUPURE TEMPÉRATURE (°C)",
      spark_title: "FENÊTRE CLASSÉE (32 PAS)",
      sim_gap: "COUPURE SIMULÉE",
      real_gap: "COUPURE CAPTEUR",
      missing_reading: "Mesure absente",
      status_within: "Conforme",
      status_risk: "Risque dépassement P90",
      auto_updating: "Mise à jour en cours",
      auto_sim: "Aperçu simulé",
      auto_every: "Auto chaque",
      auto_next: "Prochain dans",
      auto_due: "Actualisation imminente",
      refresh_title: "Actualiser la prévision",
    },
  };

  function t(key) {
    const pack = I18N[state.lang] || I18N.en;
    return pack[key] !== undefined ? pack[key] : (I18N.en[key] || key);
  }

  function countLiveDriftProbes() {
    const humCap = hasHumidity(getCurrentCave());
    const sensors = state.sensors || [];
    if (!humCap || sensors.length === 0) return 0;
    const activeAlertsSource = state.simulatedForecast ? state.simulatedAlerts : state.alerts;
    const driftAlerts = new Set(
      activeAlertsSource
        .filter((a) => !a.acknowledged && a.category === "hygrometer_drift" && a.sensor_id)
        .map((a) => a.sensor_id)
    );
    const rhVals = sensors
      .map((s) => (typeof s.humidity_rh === "number" ? s.humidity_rh : null))
      .filter((v) => v !== null)
      .sort((a, b) => a - b);
    const medianRh = rhVals.length > 0 ? rhVals[Math.floor(rhVals.length / 2)] : null;
    let count = 0;
    for (const s of sensors) {
      const rh = typeof s.humidity_rh === "number" ? s.humidity_rh : null;
      const delta = rh !== null && medianRh !== null ? Math.abs(rh - medianRh) : 0;
      if (driftAlerts.has(s.sensor_id) || Boolean(s.drift_flag) || delta >= 6) {
        count += 1;
      }
    }
    return count;
  }

  function applyLanguage(lang) {
    const normalized = lang === "fr" ? "fr" : "en";
    state.lang = normalized;
    document.documentElement.setAttribute("lang", normalized);
    try {
      localStorage.setItem("cheesestral_lang", normalized);
    } catch (_) {
      // Ignore storage restriction in private mode
    }
    document.querySelectorAll("#lang-toggle .lang-btn").forEach((btn) => {
      const active = btn.getAttribute("data-lang") === normalized;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-pressed", active ? "true" : "false");
    });
    document.querySelectorAll("[data-i18n]").forEach((node) => {
      const key = node.getAttribute("data-i18n");
      if (key) node.textContent = t(key);
    });
    const themeLabelEl = byId("theme-toggle-label");
    if (themeLabelEl) {
      const isDark = document.documentElement.getAttribute("data-theme") === "dark";
      themeLabelEl.textContent = isDark ? t("theme_light") : t("theme_dark");
    }
    const refreshBtn = byId("run-forecast-btn");
    if (refreshBtn) {
      refreshBtn.setAttribute("aria-label", t("refresh_title"));
      refreshBtn.setAttribute("title", t("refresh_title"));
    }
    updateAutoForecastPill();
    renderKpis();
    renderAlerts();
    if (state.forecast || state.telemetrySeries.length > 0) {
      renderForecastChart();
    }
    if (state.iclReport) {
      renderIclImputation();
    }
    if (state.iclClassification) {
      renderIclClassification();
    }
  }

  function initLanguage() {
    let saved = "en";
    try {
      const raw = localStorage.getItem("cheesestral_lang");
      if (raw === "fr" || raw === "en") saved = raw;
    } catch (_) {
      saved = "en";
    }
    applyLanguage(saved);
  }

  function byId(id) {
    return document.getElementById(id);
  }

  function escapeHtml(value) {
    return String(value ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#39;");
  }

  function cleanDisplayText(value) {
    return String(value ?? "")
      .replaceAll("\u2014", ", ")
      .replaceAll("\u2013", " to ")
      .replace(/(?<=[A-Za-z])-(?=[A-Za-z])/g, " ")
      .replace(/\s+-\s+/g, ", ")
      .replaceAll("_", " ");
  }

  function formatModelName(modelId) {
    if (!modelId) return "Unavailable";
    return cleanDisplayText(
      String(modelId)
        .replace(/^mistralai\//, "")
        .replace(/(?<=[A-Za-z])-(?=\d)/g, " ")
    );
  }

  function formatTime(isoStr) {
    if (!isoStr) return "N/A";
    const d = new Date(isoStr);
    if (Number.isNaN(d.getTime())) return cleanDisplayText(isoStr);
    const months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
    const hh = String(d.getUTCHours()).padStart(2, "0");
    const mm = String(d.getUTCMinutes()).padStart(2, "0");
    return months[d.getUTCMonth()] + " " + d.getUTCDate() + ", " + hh + ":" + mm + " UTC";
  }

  function formatNum(val, digits) {
    return typeof val === "number" && Number.isFinite(val) ? val.toFixed(digits) : "N/A";
  }

  function showBanner(message, kind) {
    const banner = byId("global-banner");
    const text = byId("global-banner-text");
    banner.className = "banner-row" + (kind === "error" ? " banner-error" : kind === "ok" ? " banner-ok" : "");
    text.textContent = message;
    banner.hidden = false;
  }

  function hideBanner() {
    byId("global-banner").hidden = true;
  }

  function getCurrentCave() {
    return state.caves.find((c) => c.cave_id === state.currentCaveId) || null;
  }

  function hasMatchedWeather(cave) {
    if (!cave) return false;
    return cave.has_matched_weather !== false;
  }

  function hasHumidity(cave) {
    if (!cave) return true;
    return cave.has_humidity !== false;
  }

  function syncSiteCapabilityControls() {
    const cave = getCurrentCave();
    const matched = hasMatchedWeather(cave);
    const humCap = hasHumidity(cave);

    const useToggle = byId("use-weather-covariates-toggle");
    const useLabel = byId("use-weather-covariates-label");
    const overlayToggle = byId("overlay-weather-toggle");
    const overlayLabel = byId("overlay-weather-label");
    const tag = byId("forecast-covariate-tag");

    if (!matched) {
      state.useWeatherCovariates = false;
      state.showWeather = false;
      useToggle.checked = false;
      useToggle.disabled = true;
      useLabel.classList.add("disabled");
      overlayToggle.checked = false;
      overlayToggle.disabled = true;
      overlayLabel.classList.add("disabled");
      tag.textContent = "No Matched Outdoor Weather";
      tag.className = "panel-meta-tag tag-warn";
    } else {
      useToggle.disabled = false;
      useLabel.classList.remove("disabled");
      overlayToggle.disabled = false;
      overlayLabel.classList.remove("disabled");
      useToggle.checked = state.useWeatherCovariates;
      overlayToggle.checked = state.showWeather;
    }

    // Disable RH and Dew Point metric toggles on temperature only sites
    ["metric-toggle", "bt-metric-toggle"].forEach((groupId) => {
      const grp = byId(groupId);
      if (!grp) return;
      grp.querySelectorAll(".seg-btn").forEach((btn) => {
        const m = btn.getAttribute("data-metric");
        const disable = !humCap && (m === "humidity" || m === "dew_point");
        btn.disabled = disable;
      });
    });

    // Auto hide RH and Dew Point KPI cards and metric selectors on temperature only sites
    const rhCard = byId("kpi-rh-card");
    const dewCard = byId("kpi-dew-card");
    const metricGroup = byId("metric-group");
    const btMetricGroup = byId("bt-metric-group");
    if (rhCard) rhCard.hidden = !humCap;
    if (dewCard) dewCard.hidden = !humCap;
    if (metricGroup) metricGroup.hidden = !humCap;
    if (btMetricGroup) btMetricGroup.hidden = !humCap;

    if (!humCap) {
      if (state.metric !== "temperature") {
        state.metric = "temperature";
        byId("metric-toggle").querySelectorAll(".seg-btn").forEach((b) => {
          b.classList.toggle("active", b.getAttribute("data-metric") === "temperature");
        });
      }
      if (state.btMetric !== "temperature") {
        state.btMetric = "temperature";
        byId("bt-metric-toggle").querySelectorAll(".seg-btn").forEach((b) => {
          b.classList.toggle("active", b.getAttribute("data-metric") === "temperature");
        });
      }
    }

    // Hide humidity dependent fault simulation scenarios on temperature only sites
    const scenarioSel = byId("scenario-select");
    scenarioSel.querySelectorAll("option[data-needs-humidity='true']").forEach((opt) => {
      opt.hidden = !humCap;
      opt.disabled = !humCap;
    });
    if (!humCap && ["conflict", "condensation", "hygrometer_drift"].includes(state.scenario)) {
      state.scenario = "none";
      scenarioSel.value = "none";
    }
  }

  async function apiFetch(url, options) {
    const res = await fetch(url, options);
    if (!res.ok) {
      let msg = "Request failed with status " + res.status;
      try {
        const body = await res.json();
        if (body && body.detail) {
          msg = typeof body.detail === "string" ? cleanDisplayText(body.detail) : JSON.stringify(body.detail);
        }
      } catch (_) {
        // Ignore non JSON body parse failures
      }
      throw new Error(msg);
    }
    return res;
  }

  function updateStatusBadge() {
    const dot = byId("status-dot");
    const text = byId("status-text");
    const health = state.health;
    const fc = state.forecast;

    if (!health) {
      dot.className = "status-dot error";
      text.textContent = "Offline API unreachable";
      return;
    }

    const activeModel = fc ? formatModelName(fc.model_used) : formatModelName(health.default_model);
    const latency = fc && typeof fc.inference_ms === "number" ? " | " + Math.round(fc.inference_ms) + " ms" : "";
    const modePrefix = health.offline_ready ? "Local Offline" : "Local Mode";

    dot.className = health.timestral_available ? "status-dot online" : "status-dot warn";
    text.textContent = modePrefix + " | " + activeModel + latency;
  }

  function renderKpis() {
    const cave = getCurrentCave();
    const humCap = hasHumidity(cave);
    const fc = state.forecast;
    const lastHistIdx = fc && fc.history_temp_c ? fc.history_temp_c.length - 1 : -1;
    const lastTel = state.telemetrySeries.length > 0 ? state.telemetrySeries[state.telemetrySeries.length - 1] : null;

    const currentTemp =
      lastHistIdx >= 0 && typeof fc.history_temp_c[lastHistIdx] === "number"
        ? fc.history_temp_c[lastHistIdx]
        : cave && typeof cave.current_temp_c === "number"
        ? cave.current_temp_c
        : lastTel
        ? lastTel.temperature_c
        : null;

    const currentRh = humCap
      ? lastHistIdx >= 0 && fc.history_rh_pct && typeof fc.history_rh_pct[lastHistIdx] === "number"
        ? fc.history_rh_pct[lastHistIdx]
        : cave && typeof cave.current_rh_pct === "number"
        ? cave.current_rh_pct
        : lastTel
        ? lastTel.humidity_rh
        : null
      : null;

    const currentDew = humCap
      ? lastHistIdx >= 0 && fc.history_dew_point_c && typeof fc.history_dew_point_c[lastHistIdx] === "number"
        ? fc.history_dew_point_c[lastHistIdx]
        : cave && typeof cave.current_dew_point_c === "number"
        ? cave.current_dew_point_c
        : lastTel
        ? lastTel.dew_point_c
        : null
      : null;

    byId("kpi-temp").textContent = formatNum(currentTemp, 1);
    byId("kpi-rh").textContent = humCap ? formatNum(currentRh, 1) : "N/A";
    byId("kpi-dew").textContent = humCap ? formatNum(currentDew, 1) : "N/A";

    if (cave) {
      const heroTitle = byId("hero-site-title");
      const heroMeta = byId("hero-site-meta");
      const sbName = byId("sidebar-site-name");
      const sbTemp = byId("sidebar-target-temp");
      const sbRh = byId("sidebar-target-rh");
      if (heroTitle) {
        heroTitle.textContent = cleanDisplayText(cave.name || "Cheese cave intelligence") + ".";
      }
      if (heroMeta) {
        heroMeta.textContent =
          cleanDisplayText(cave.cheese_style || "Cold storage site") +
          ". Zero shot Timestral forecasting running locally on CPU with zero cloud dependency.";
      }
      if (sbName) {
        sbName.textContent = cleanDisplayText(cave.name || cave.cave_id);
      }
      if (sbTemp) {
        sbTemp.textContent = cave.target_temp_c.toFixed(1) + " ± " + cave.temp_tolerance_c.toFixed(1) + " °C";
      }
      if (sbRh) {
        sbRh.textContent = humCap
          ? cave.target_rh_pct.toFixed(0) + " ± " + cave.rh_tolerance_pct.toFixed(0) + "%"
          : "None";
      }

      const tempTargetEl = byId("kpi-temp-target");
      const tempOk = currentTemp !== null && Math.abs(currentTemp - cave.target_temp_c) <= cave.temp_tolerance_c;
      tempTargetEl.textContent = "Target " + cave.target_temp_c.toFixed(1) + " ± " + cave.temp_tolerance_c.toFixed(1) + " °C";
      tempTargetEl.className = "kpi-meta " + (currentTemp === null ? "" : tempOk ? "ok" : "warn");

      const rhTargetEl = byId("kpi-rh-target");
      if (!humCap) {
        rhTargetEl.textContent = "Not instrumented";
        rhTargetEl.className = "kpi-meta";
      } else {
        const rhOk = currentRh !== null && Math.abs(currentRh - cave.target_rh_pct) <= cave.rh_tolerance_pct;
        rhTargetEl.textContent = "Target " + cave.target_rh_pct.toFixed(0) + " ± " + cave.rh_tolerance_pct.toFixed(0) + " %";
        rhTargetEl.className = "kpi-meta " + (currentRh === null ? "" : rhOk ? "ok" : "warn");
      }

      const sourceLabel = cave.dataset_source ? cleanDisplayText(cave.dataset_source) : "local telemetry";
      const weatherNote = hasMatchedWeather(cave) ? "Outdoor temp matched" : "No outdoor weather";
      byId("cave-style-line").textContent =
        "Target " + cave.target_temp_c.toFixed(1) + " °C" +
        (humCap ? " and " + cave.target_rh_pct.toFixed(0) + "% RH" : "") +
        " | " + sourceLabel +
        " | " + weatherNote;
    }

    const marginEl = byId("kpi-margin");
    const dewCardEl = byId("kpi-dew-card");
    if (dewCardEl) {
      dewCardEl.classList.remove("kpi-card-warn", "kpi-card-crit");
    }

    if (!humCap) {
      marginEl.textContent = "Not instrumented";
      marginEl.className = "kpi-meta";
    } else {
      let minMargin = null;
      if (fc && Array.isArray(fc.condensation_margin_p90_c) && fc.condensation_margin_p90_c.length > 0) {
        const finite = fc.condensation_margin_p90_c.filter((v) => typeof v === "number" && Number.isFinite(v));
        if (finite.length > 0) {
          minMargin = Math.min(...finite);
        }
      }
      if (minMargin !== null && Number.isFinite(minMargin)) {
        marginEl.textContent =
          (state.lang === "fr" ? "Marge P90 min " : "Min P90 margin ") +
          minMargin.toFixed(2) + " °C" +
          (minMargin < 0 ? (state.lang === "fr" ? " (risque condensation)" : " (condensation risk)") : "");
        marginEl.className = "kpi-meta " + (minMargin < 0.5 ? "crit" : minMargin < 1.5 ? "warn" : "ok");
        if (dewCardEl) {
          if (minMargin < 0.5) dewCardEl.classList.add("kpi-card-crit");
          else if (minMargin < 1.5) dewCardEl.classList.add("kpi-card-warn");
        }
      } else {
        marginEl.textContent = state.lang === "fr" ? "Lancer une prévision" : "Run forecast for margin";
        marginEl.className = "kpi-meta";
      }
    }

    const openAlerts = state.alerts.filter((a) => !a.acknowledged && !a.simulated);
    const critCount = openAlerts.filter((a) => a.severity === "critical").length;
    const warnCount = openAlerts.filter((a) => a.severity === "warning").length;
    const liveDriftCount = countLiveDriftProbes();
    const alertsCardEl = byId("kpi-alerts-card");
    if (alertsCardEl) {
      alertsCardEl.classList.remove("kpi-card-warn", "kpi-card-crit");
    }
    byId("kpi-alerts").textContent = String(openAlerts.length);
    const alertsDetailEl = byId("kpi-alerts-detail");
    if (state.simulatedForecast) {
      alertsDetailEl.textContent = "Real open log (simulation preview active)";
      alertsDetailEl.className = "kpi-meta warn";
    } else if (openAlerts.length === 0 && liveDriftCount > 0) {
      const noun = liveDriftCount === 1
        ? (state.lang === "fr" ? "dérive sonde" : "live probe drift")
        : (state.lang === "fr" ? "dérives sondes" : "live probe drifts");
      alertsDetailEl.textContent = "0 HACCP | " + liveDriftCount + " " + noun;
      alertsDetailEl.className = "kpi-meta warn";
      if (alertsCardEl) alertsCardEl.classList.add("kpi-card-warn");
    } else if (openAlerts.length === 0) {
      alertsDetailEl.textContent = t("no_excursions");
      alertsDetailEl.className = "kpi-meta ok";
    } else {
      alertsDetailEl.textContent = critCount + " critical, " + warnCount + " warning";
      alertsDetailEl.className = "kpi-meta " + (critCount > 0 ? "crit" : "warn");
      if (alertsCardEl) alertsCardEl.classList.add(critCount > 0 ? "kpi-card-crit" : "kpi-card-warn");
    }

    const modelEl = byId("kpi-model");
    const latEl = byId("kpi-latency");
    const tagEl = byId("forecast-covariate-tag");
    if (fc) {
      modelEl.textContent = formatModelName(fc.model_used);
      const covParts = [];
      if (!hasMatchedWeather(cave)) {
        covParts.push("No Matched Outdoor Weather");
      } else if (fc.used_covariates) {
        covParts.push("Weather active");
      } else {
        covParts.push("Weather off");
      }
      if (fc.used_calendar_covariates) {
        covParts.push("Calendar");
      }
      if (fc.conformal_calibrated) {
        covParts.push("Conformal");
      }
      latEl.textContent = Math.round(fc.inference_ms || 0) + " ms | " + covParts.join(" | ");

      const tagParts = [];
      if (!hasMatchedWeather(cave)) {
        tagParts.push("No Matched Outdoor Weather");
      } else if (fc.used_covariates) {
        tagParts.push("Weather Covariates");
      } else {
        tagParts.push("No External Weather");
      }
      if (fc.used_calendar_covariates) {
        tagParts.push("Calendar");
      }
      if (fc.conformal_calibrated) {
        tagParts.push("Conformal");
      }
      tagEl.textContent = tagParts.join(" + ");
      tagEl.className = !hasMatchedWeather(cave)
        ? "panel-meta-tag tag-warn"
        : fc.used_covariates
        ? "panel-meta-tag tag-ok"
        : "panel-meta-tag";
    } else if (state.health) {
      modelEl.textContent = formatModelName(state.health.default_model);
      latEl.textContent = state.health.timestral_available ? "Timestral local ready" : "Baseline fallback mode";
      if (!hasMatchedWeather(cave)) {
        tagEl.textContent = "No Matched Outdoor Weather";
        tagEl.className = "panel-meta-tag tag-warn";
      }
    }
  }

  function renderForecastChart() {
    const cave = getCurrentCave();
    window.CheesestralCharts.renderForecastChart(
      byId("forecast-chart-container"),
      byId("forecast-tooltip"),
      {
        metric: state.metric,
        forecast: state.forecast,
        telemetrySeries: state.telemetrySeries,
        weatherSeries: state.weatherSeries,
        showWeather: state.showWeather && hasMatchedWeather(cave),
        cave,
        historyHours: state.historyHours,
      }
    );
  }

  function renderSensors() {
    const grid = byId("sensor-grid");
    const tag = byId("sensor-count-tag");
    const sensors = state.sensors;
    const humCap = hasHumidity(getCurrentCave());

    tag.textContent = sensors.length + (sensors.length === 1 ? " probe" : " probes");

    if (!sensors || sensors.length === 0) {
      grid.innerHTML = "<div class='empty-state'>No individual sensor probes found. Import a CSV logger export below.</div>";
      return;
    }

    const activeAlertsSource = state.simulatedForecast ? state.simulatedAlerts : state.alerts;
    const driftAlerts = new Set(
      activeAlertsSource
        .filter((a) => !a.acknowledged && a.category === "hygrometer_drift" && a.sensor_id)
        .map((a) => a.sensor_id)
    );

    const rhVals = sensors
      .map((s) => (typeof s.humidity_rh === "number" ? s.humidity_rh : null))
      .filter((v) => v !== null)
      .sort((a, b) => a - b);
    const medianRh = rhVals.length > 0 ? rhVals[Math.floor(rhVals.length / 2)] : null;

    grid.innerHTML = sensors
      .map((s) => {
        const rh = typeof s.humidity_rh === "number" ? s.humidity_rh : null;
        const delta = rh !== null && medianRh !== null ? Math.abs(rh - medianRh) : 0;
        const flagged = driftAlerts.has(s.sensor_id) || Boolean(s.drift_flag);
        const status = !humCap ? "ok" : flagged || delta >= 6 ? "crit" : delta >= 3 ? "warn" : "ok";
        const badgeLabel = !humCap
          ? "Active"
          : status === "crit"
          ? "Critical Drift"
          : status === "warn"
          ? "Warning Drift"
          : "Nominal";
        const badgeCls =
          status === "crit" ? "badge-crit" : status === "warn" ? "badge-warn" : "badge-ok";
        const cardCls =
          status === "crit" ? "sensor-card drift-crit" : status === "warn" ? "sensor-card drift-warn" : "sensor-card";

        const hasAmps = typeof s.compressor_amps === "number" && Number.isFinite(s.compressor_amps);
        const hasDuty = typeof s.compressor_on === "number" && Number.isFinite(s.compressor_on);
        const ctSummary = hasAmps
          ? "Compressor: " + s.compressor_amps.toFixed(1) + " A" + (hasDuty ? " | Duty " + Math.round(s.compressor_on * 100) + "%" : "")
          : hasDuty
          ? "Compressor duty: " + Math.round(s.compressor_on * 100) + "%"
          : null;

        const noteText = !humCap
          ? (ctSummary ? ctSummary + " | " : "Temp only probe | ") + formatTime(s.timestamp)
          : (ctSummary ? ctSummary + " | " : "Median delta: " + delta.toFixed(1) + "% RH | ") + formatTime(s.timestamp);

        return (
          "<article class='" + cardCls + "'>" +
          "<div class='sensor-card-top'>" +
          "<span class='sensor-id'>" + escapeHtml(s.sensor_id) + "</span>" +
          "<span class='badge " + badgeCls + "'>" + badgeLabel + "</span>" +
          "</div>" +
          "<div class='sensor-metrics'>" +
          "<div><div class='sensor-metric-label'>Temp</div><div class='sensor-metric-value'>" + formatNum(s.temperature_c, 1) + "°</div></div>" +
          "<div><div class='sensor-metric-label'>RH</div><div class='sensor-metric-value'>" + (rh !== null ? formatNum(rh, 1) + "%" : "N/A") + "</div></div>" +
          "<div><div class='sensor-metric-label'>Dew</div><div class='sensor-metric-value'>" + (typeof s.dew_point_c === "number" ? formatNum(s.dew_point_c, 1) + "°" : "N/A") + "</div></div>" +
          "</div>" +
          "<div class='sensor-note'>" + noteText + "</div>" +
          "</article>"
        );
      })
      .join("");
  }

  function buildAlertCardHtml(a, forceReadOnly) {
    const isSimulated = Boolean(a.simulated) || Boolean(forceReadOnly);
    const sevCls = a.severity === "critical" ? "badge-crit" : a.severity === "warning" ? "badge-warn" : "badge-info";
    const catLabel = CATEGORY_LABELS[a.category] || cleanDisplayText(a.category);
    const simBadge = isSimulated ? "<span class='badge badge-warn'>Simulated</span>" : "";
    const leadBadge =
      typeof a.lead_time_hours === "number" && Number.isFinite(a.lead_time_hours)
        ? "<span class='badge badge-info'>Lead time: " + a.lead_time_hours.toFixed(1) + " h</span>"
        : "";
    const occBadge =
      !isSimulated && typeof a.occurrence_count === "number" && a.occurrence_count > 1
        ? "<span class='badge badge-info'>Seen " + a.occurrence_count + " times</span>"
        : "";
    const sensorBadge = a.sensor_id
      ? "<span class='badge badge-info'>" + escapeHtml(a.sensor_id) + "</span>"
      : "";
    const cardCls =
      "alert-card severity-" +
      escapeHtml(a.severity || "info") +
      (isSimulated ? " simulated" : "") +
      (!isSimulated && a.acknowledged ? " acknowledged" : "");

    let actionBlock;
    if (isSimulated) {
      actionBlock =
        "<div class='alert-sim-note'>Read only simulation preview. Corrective actions are disabled so simulated faults cannot enter HACCP records.</div>";
    } else if (a.acknowledged) {
      actionBlock =
        "<div class='alert-ack-note'><strong>Acknowledged:</strong> " +
        escapeHtml(cleanDisplayText(a.corrective_action || "Logged by operator.")) +
        "</div>";
    } else {
      actionBlock =
        "<form class='alert-action-form' data-alert-id='" + escapeHtml(a.id) + "'>" +
        "<input type='text' class='swiss-input' name='corrective_action' placeholder='Enter corrective action note' required>" +
        "<button type='submit' class='btn btn-secondary'>Acknowledge</button>" +
        "</form>";
    }

    return (
      "<article class='" + cardCls + "'>" +
      "<div class='alert-top'>" +
      "<div class='alert-badges'>" +
      simBadge +
      "<span class='badge " + sevCls + "'>" + escapeHtml(a.severity) + "</span>" +
      "<span class='badge badge-info'>" + escapeHtml(catLabel) + "</span>" +
      leadBadge +
      occBadge +
      sensorBadge +
      "</div>" +
      "<span class='alert-time'>" + formatTime(a.last_seen_at || a.created_at) + "</span>" +
      "</div>" +
      "<h3 class='alert-title'>" + escapeHtml(cleanDisplayText(a.title)) + "</h3>" +
      "<p class='alert-detail'>" + escapeHtml(cleanDisplayText(a.detail)) + "</p>" +
      actionBlock +
      "</article>"
    );
  }

  function renderAlerts() {
    const list = byId("alerts-list");
    const simBanner = byId("simulation-banner");
    simBanner.hidden = !state.simulatedForecast;

    let realItems = state.alerts.filter((a) => !a.simulated);
    if (state.alertFilter === "active") {
      realItems = realItems.filter((a) => !a.acknowledged);
    }
    realItems.sort((a, b) => {
      if (a.acknowledged !== b.acknowledged) return a.acknowledged ? 1 : -1;
      return Date.parse(b.last_seen_at || b.created_at || 0) - Date.parse(a.last_seen_at || a.created_at || 0);
    });

    const parts = [];
    if (state.simulatedForecast) {
      if (state.simulatedAlerts.length > 0) {
        parts.push(state.simulatedAlerts.map((a) => buildAlertCardHtml(a, true)).join(""));
      } else {
        parts.push("<div class='empty-state'>No fault alerts triggered for this simulated scenario.</div>");
      }
      if (realItems.length > 0) {
        parts.push("<div class='alerts-divider'>Persisted Real HACCP Log</div>");
      }
    }

    if (realItems.length > 0) {
      parts.push(realItems.map((a) => buildAlertCardHtml(a, false)).join(""));
    } else if (!state.simulatedForecast) {
      const liveDriftCount = countLiveDriftProbes();
      if (liveDriftCount > 0) {
        parts.push(
          "<div class='alerts-drift-note'>" +
            (state.lang === "fr"
              ? "Aucune alerte HACCP enregistrée, mais " + liveDriftCount + " sonde présente une dérive en direct. La prévision horaire automatique suit le risque."
              : "No persisted HACCP alerts yet, but " + liveDriftCount + " live probe drift detected on the latest reading. Automatic hourly forecast monitors excursion risk.") +
            "</div>"
        );
      }
      parts.push(
        "<div class='empty-state'>" +
          (state.alertFilter === "active"
            ? (state.lang === "fr" ? "Aucune alerte ouverte pour ce site." : "No open alerts for this site.")
            : (state.lang === "fr" ? "Aucune alerte enregistrée pour ce site." : "No alerts recorded yet for this site.")) +
          "</div>"
      );
    }

    list.innerHTML = parts.join("");

    list.querySelectorAll(".alert-action-form").forEach((form) => {
      form.addEventListener("submit", async function (evt) {
        evt.preventDefault();
        const alertId = form.getAttribute("data-alert-id");
        const input = form.querySelector("input[name='corrective_action']");
        const btn = form.querySelector("button[type='submit']");
        const note = input.value.trim();
        if (!note) return;
        btn.disabled = true;
        try {
          const res = await apiFetch("/api/alerts/" + encodeURIComponent(alertId) + "/acknowledge", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ corrective_action: note }),
          });
          const updated = await res.json();
          const idx = state.alerts.findIndex((x) => x.id === updated.id);
          if (idx >= 0) {
            state.alerts[idx] = updated;
          }
          renderAlerts();
          renderSensors();
          renderKpis();
          showBanner("Corrective action saved to local HACCP log.", "ok");
        } catch (err) {
          showBanner("Failed to acknowledge alert: " + err.message, "error");
          btn.disabled = false;
        }
      });
    });
  }

  function renderBacktestExplorer() {
    const report = state.backtestReport;
    const strip = byId("bt-window-strip");
    const tag = byId("bt-explorer-tag");
    const sumEl = byId("bt-explorer-summary");
    const mainBox = byId("bt-explorer-main-chart");
    const subBox = byId("bt-explorer-sub-chart");
    const tooltip = byId("bt-explorer-tooltip");
    const traces = report && Array.isArray(report.window_traces) ? report.window_traces : [];

    if (traces.length === 0) {
      strip.innerHTML = "<button type='button' class='win-btn active' data-window='all'>All Windows Overview</button>";
      tag.textContent = "Waiting for traces";
      sumEl.hidden = true;
      window.CheesestralCharts.renderBacktestExplorer(mainBox, subBox, tooltip, report, {
        selectedWindow: "all",
        metric: state.btMetric,
        showBaseline: state.btShowBaseline,
        show28m: state.btShow28m,
        showMisses: state.btShowMisses,
      });
      return;
    }

    if (state.btWindow !== "all" && !traces.some((t) => String(t.window_index) === String(state.btWindow))) {
      state.btWindow = "all";
    }

    tag.textContent = traces.length + (state.lang === "fr" ? " fenêtres chargées" : " rolling windows loaded");
    const winSel = byId("backtest-windows-select");
    if (winSel && Array.from(winSel.options).some((o) => o.value === String(traces.length))) {
      winSel.value = String(traces.length);
    }
    const winBtns = [
      "<button type='button' class='win-btn" + (state.btWindow === "all" ? " active" : "") + "' data-window='all'>All Windows Overview</button>",
    ];
    traces.forEach((tr) => {
      const s = window.CheesestralCharts.getTraceMetricSeries(tr, state.btMetric);
      const maeBadge = s.mae !== null ? "<span class='win-mae'>" + s.mae.toFixed(2) + "</span>" : "";
      const active = String(state.btWindow) === String(tr.window_index) ? " active" : "";
      winBtns.push(
        "<button type='button' class='win-btn" + active + "' data-window='" + escapeHtml(tr.window_index) + "'>W" + escapeHtml(tr.window_index) + maeBadge + "</button>"
      );
    });
    strip.innerHTML = winBtns.join("");

    strip.querySelectorAll(".win-btn").forEach((btn) => {
      btn.addEventListener("click", function () {
        state.btWindow = btn.getAttribute("data-window");
        renderBacktestExplorer();
      });
    });

    // Populate summary strip
    sumEl.hidden = false;
    if (state.btWindow === "all") {
      const seriesList = traces.map((tr) => window.CheesestralCharts.getTraceMetricSeries(tr, state.btMetric));
      const maes = seriesList.map((s) => s.mae).filter((v) => v !== null);
      const bMaes = seriesList.map((s) => s.baseMae).filter((v) => v !== null);
      const covs = seriesList.map((s) => s.cov).filter((v) => v !== null);
      const totalMisses = seriesList.reduce((acc, s) => acc + (s.misses || 0), 0);
      const meanMae = maes.length ? maes.reduce((a, b) => a + b, 0) / maes.length : null;
      const meanBMae = bMaes.length ? bMaes.reduce((a, b) => a + b, 0) / bMaes.length : null;
      const meanCov = covs.length ? covs.reduce((a, b) => a + b, 0) / covs.length : null;
      const unit = seriesList[0] ? seriesList[0].unit : "";
      sumEl.innerHTML =
        "<div class='bt-sum-cell'><span class='bt-sum-label'>Windows</span><span class='bt-sum-value'>" + traces.length + "</span></div>" +
        "<div class='bt-sum-cell'><span class='bt-sum-label'>Mean Timestral MAE</span><span class='bt-sum-value'>" + formatNum(meanMae, 3) + " " + unit + "</span></div>" +
        "<div class='bt-sum-cell'><span class='bt-sum-label'>Mean Baseline MAE</span><span class='bt-sum-value'>" + formatNum(meanBMae, 3) + " " + unit + "</span></div>" +
        "<div class='bt-sum-cell'><span class='bt-sum-label'>Mean 80% Coverage</span><span class='bt-sum-value'>" + formatNum(meanCov, 1) + "%</span></div>" +
        "<div class='bt-sum-cell'><span class='bt-sum-label'>Total Out of Band</span><span class='bt-sum-value'>" + totalMisses + " steps</span></div>" +
        "<div class='bt-sum-cell'><span class='bt-sum-label'>Model Engine</span><span class='bt-sum-value'>" + escapeHtml(formatModelName(report.model_used)) + "</span></div>";
    } else {
      const tr = traces.find((t) => String(t.window_index) === String(state.btWindow)) || traces[0];
      const s = window.CheesestralCharts.getTraceMetricSeries(tr, state.btMetric);
      sumEl.innerHTML =
        "<div class='bt-sum-cell'><span class='bt-sum-label'>Origin (UTC)</span><span class='bt-sum-value'>" + escapeHtml(formatTime(tr.origin_timestamp)) + "</span></div>" +
        "<div class='bt-sum-cell'><span class='bt-sum-label'>Window MAE</span><span class='bt-sum-value'>" + formatNum(s.mae, 3) + " " + s.unit + "</span></div>" +
        "<div class='bt-sum-cell'><span class='bt-sum-label'>Baseline MAE</span><span class='bt-sum-value'>" + formatNum(s.baseMae, 3) + " " + s.unit + "</span></div>" +
        "<div class='bt-sum-cell'><span class='bt-sum-label'>80% Coverage</span><span class='bt-sum-value'>" + formatNum(s.cov, 1) + "%</span></div>" +
        "<div class='bt-sum-cell'><span class='bt-sum-label'>Pinball Loss</span><span class='bt-sum-value'>" + formatNum(s.pinball, 3) + "</span></div>" +
        "<div class='bt-sum-cell'><span class='bt-sum-label'>Out of Band Misses</span><span class='bt-sum-value'>" + (s.misses !== null ? s.misses + " steps" : "N/A") + "</span></div>";
    }

    window.CheesestralCharts.renderBacktestExplorer(mainBox, subBox, tooltip, report, {
      selectedWindow: state.btWindow,
      metric: state.btMetric,
      showBaseline: state.btShowBaseline,
      show28m: state.btShow28m,
      showMisses: state.btShowMisses,
    });
  }

  function renderBacktest(report) {
    const container = byId("backtest-content");
    if (!report) {
      container.innerHTML =
        "<div class='empty-state'>Run the rolling origin benchmark to evaluate Temperature, Humidity, and Dew Point metrics, model ablations, clean false positive rates, pre breach lead times, and real event recall.</div>";
      renderBacktestExplorer();
      return;
    }

    const humCap = hasHumidity(getCurrentCave());
    const scenarios = Array.isArray(report.fault_scenarios) ? report.fault_scenarios : [];
    const scenarioRowsHtml = scenarios.length
      ? scenarios
          .map((s) => {
            const name = cleanDisplayText(s.scenario || s.name || s.fault || "Scenario");
            const detected = Boolean(s.detected ?? s.triggered ?? s.hit ?? false);
            const preBreach =
              typeof s.pre_breach_lead_time_hours === "number" && Number.isFinite(s.pre_breach_lead_time_hours)
                ? s.pre_breach_lead_time_hours.toFixed(2) + " h"
                : "N/A";
            const forecastLead =
              typeof s.lead_time_hours === "number" && Number.isFinite(s.lead_time_hours)
                ? s.lead_time_hours.toFixed(1) + " h"
                : "N/A";
            const severity = s.severity ? escapeHtml(cleanDisplayText(s.severity)) : "N/A";
            const note = s.note
              ? cleanDisplayText(s.note)
              : typeof s.alerts_count === "number"
              ? s.alerts_count + (s.alerts_count === 1 ? " matching alert triggered" : " matching alerts triggered")
              : cleanDisplayText(s.detail || s.category || "Evaluated on real baseline");
            return (
              "<tr>" +
              "<td><strong>" + escapeHtml(name) + "</strong></td>" +
              "<td><span class='badge " + (detected ? "badge-ok" : "badge-warn") + "'>" + (detected ? "Detected" : "Missed") + "</span></td>" +
              "<td class='mono'>" + preBreach + "</td>" +
              "<td class='mono'>" + forecastLead + "</td>" +
              "<td class='mono'>" + severity + "</td>" +
              "<td>" + escapeHtml(note) + "</td>" +
              "</tr>"
            );
          })
          .join("")
      : "<tr><td colspan='6' class='mono'>No fault scenarios returned.</td></tr>";

    // Ablations table
    const ablations = Array.isArray(report.ablations) ? report.ablations : [];
    let ablationsHtml = "";
    if (ablations.length > 0) {
      const validTempMaes = ablations
        .map((a) => (typeof a.temp_mae_c === "number" ? a.temp_mae_c : Infinity))
        .filter((v) => Number.isFinite(v));
      const bestTempMae = validTempMaes.length > 0 ? Math.min(...validTempMaes) : null;

      const ablationRows = ablations
        .map((a) => {
          const isBest = bestTempMae !== null && typeof a.temp_mae_c === "number" && Math.abs(a.temp_mae_c - bestTempMae) < 1e-6;
          const weatherFlag = a.used_weather ? "Yes" : "No";
          const pinballCell = humCap
            ? formatNum(a.temp_pinball_loss, 3) + " / " + formatNum(a.rh_pinball_loss, 2) + " / " + formatNum(a.dp_pinball_loss, 3)
            : formatNum(a.temp_pinball_loss, 3);
          const covCell = humCap
            ? formatNum(a.temp_coverage_80_pct, 1) + "% / " + formatNum(a.rh_coverage_80_pct, 1) + "% / " + formatNum(a.dp_coverage_80_pct, 1) + "%"
            : formatNum(a.temp_coverage_80_pct, 1) + "%";
          const lat = typeof a.inference_ms_avg === "number" ? a.inference_ms_avg.toFixed(1) + " ms" : "N/A";
          return (
            "<tr class='" + (isBest ? "row-best" : "") + "'>" +
            "<td><strong>" + escapeHtml(formatModelName(a.name || a.model_id)) + "</strong></td>" +
            "<td class='mono'>" + weatherFlag + "</td>" +
            "<td class='mono'>" + formatNum(a.temp_mae_c, 3) + " °C</td>" +
            (humCap ? "<td class='mono'>" + formatNum(a.rh_mae_pct, 2) + " %</td>" : "") +
            (humCap ? "<td class='mono'>" + formatNum(a.dp_mae_c, 3) + " °C</td>" : "") +
            "<td class='mono'>" + pinballCell + "</td>" +
            "<td class='mono'>" + covCell + "</td>" +
            "<td class='mono'>" + lat + "</td>" +
            "</tr>"
          );
        })
        .join("");

      ablationsHtml =
        "<div class='bt-section'>" +
        "<h3 class='bt-section-title'>Model and Covariate Ablation Comparison</h3>" +
        "<div class='table-scroll'>" +
        "<table class='swiss-table'>" +
        "<thead><tr><th>Variant</th><th>Weather</th><th>Temp MAE</th>" +
        (humCap ? "<th>RH MAE</th><th>Dew Point MAE</th><th>Pinball (T / RH / DP)</th><th>80% Coverage (T / RH / DP)</th>" : "<th>Temp Pinball</th><th>80% Coverage</th>") +
        "<th>Avg Latency</th></tr></thead>" +
        "<tbody>" + ablationRows + "</tbody>" +
        "</table>" +
        "</div>" +
        "</div>";
    }

    // Clean false positive rate badges
    const fprObj = report.clean_false_positive_rates && typeof report.clean_false_positive_rates === "object"
      ? report.clean_false_positive_rates
      : {};
    const fprKeys = Object.keys(fprObj);
    let fprHtml = "";
    if (fprKeys.length > 0) {
      const pills = fprKeys
        .map((k) => {
          const val = Number(fprObj[k]);
          const cls = val <= 5 ? "ok" : val <= 20 ? "warn" : "crit";
          const label = CATEGORY_LABELS[k] || cleanDisplayText(k);
          return "<span class='fpr-pill " + cls + "'><span>" + escapeHtml(label) + ":</span><strong>" + formatNum(val, 1) + "%</strong></span>";
        })
        .join("");
      fprHtml =
        "<div class='bt-section'>" +
        "<h3 class='bt-section-title'>Clean Baseline False Positive Rate (FPR)</h3>" +
        "<div class='fpr-grid'>" + pills + "</div>" +
        "</div>";
    }

    // Real event evaluation box
    let realEventHtml = "";
    const rev = report.real_event_evaluation;
    if (rev && typeof rev === "object") {
      const totalEv = rev.total_events ?? rev.events_evaluated ?? 0;
      const detectedEv = rev.detected_events ?? rev.events_detected ?? 0;
      const recallPct =
        typeof rev.recall_pct === "number"
          ? rev.recall_pct.toFixed(1) + "%"
          : totalEv > 0
          ? ((detectedEv / totalEv) * 100).toFixed(1) + "%"
          : "N/A";
      const summaryStats = [
        "<span>Events evaluated: <strong>" + escapeHtml(totalEv) + "</strong></span>",
        "<span>Detected: <strong>" + escapeHtml(detectedEv) + "</strong></span>",
        "<span>Recall: <strong>" + escapeHtml(recallPct) + "</strong></span>",
      ];
      let evBreakdownHtml = "";
      if (Array.isArray(rev.events) && rev.events.length > 0) {
        const byType = {};
        rev.events.forEach((ev) => {
          const t = cleanDisplayText(ev.event_type || "event");
          byType[t] = (byType[t] || 0) + 1;
        });
        const typeStr = Object.keys(byType).map((k) => k + " (" + byType[k] + ")").join(", ");
        evBreakdownHtml = "<div class='alert-detail'>Event types: " + escapeHtml(typeStr) + "</div>";
      }
      const revNote = rev.note || rev.summary || "";
      realEventHtml =
        "<div class='bt-section'>" +
        "<div class='real-event-box'>" +
        "<h3 class='bt-section-title' style='margin:0'>Real Ground Truth Event Evaluation</h3>" +
        "<div class='real-event-stats'>" + summaryStats.join("") + "</div>" +
        evBreakdownHtml +
        (revNote ? "<div class='alert-detail'>" + escapeHtml(cleanDisplayText(revNote)) + "</div>" : "") +
        "</div>" +
        "</div>";
    }

    const rhBtCard = humCap
      ? "<div class='bt-card'>" +
        "<div class='bt-card-label'>Relative Humidity</div>" +
        "<div class='bt-card-value'>" + formatNum(report.rh_mae_pct, 2) + " % MAE</div>" +
        "<div class='bt-card-compare'>Baseline: " + formatNum(report.baseline_rh_mae_pct, 2) + " %</div>" +
        "<div class='bt-card-subgrid'>" +
        "<span>RMSE: <strong>" + formatNum(report.rh_rmse_pct, 2) + "</strong></span>" +
        "<span>Pinball: <strong>" + formatNum(report.rh_pinball_loss, 2) + "</strong></span>" +
        "<span>80% Cov: <strong>" + formatNum(report.rh_coverage_80_pct, 1) + "%</strong></span>" +
        "<span>Width: <strong>" + formatNum(report.rh_interval_width_pct, 2) + " %</strong></span>" +
        "</div>" +
        "</div>"
      : "";
    const dpBtCard = humCap
      ? "<div class='bt-card'>" +
        "<div class='bt-card-label'>Dew Point (Direct Target)</div>" +
        "<div class='bt-card-value'>" + formatNum(report.dp_mae_c, 3) + " °C MAE</div>" +
        "<div class='bt-card-compare'>" + report.windows_evaluated + " rolling windows evaluated</div>" +
        "<div class='bt-card-subgrid'>" +
        "<span>RMSE: <strong>" + formatNum(report.dp_rmse_c, 3) + "</strong></span>" +
        "<span>Pinball: <strong>" + formatNum(report.dp_pinball_loss, 3) + "</strong></span>" +
        "<span>80% Cov: <strong>" + formatNum(report.dp_coverage_80_pct, 1) + "%</strong></span>" +
        "<span>Width: <strong>" + formatNum(report.dp_interval_width_c, 2) + " °C</strong></span>" +
        "</div>" +
        "</div>"
      : "";

    container.innerHTML =
      "<div class='" + (humCap ? "backtest-metrics-grid-3" : "kpi-strip") + "'>" +
      "<div class='bt-card'>" +
      "<div class='bt-card-label'>Temperature</div>" +
      "<div class='bt-card-value'>" + formatNum(report.temp_mae_c, 3) + " °C MAE</div>" +
      "<div class='bt-card-compare'>Baseline: " + formatNum(report.baseline_temp_mae_c, 3) + " °C</div>" +
      "<div class='bt-card-subgrid'>" +
      "<span>RMSE: <strong>" + formatNum(report.temp_rmse_c, 3) + "</strong></span>" +
      "<span>Pinball: <strong>" + formatNum(report.temp_pinball_loss, 3) + "</strong></span>" +
      "<span>80% Cov: <strong>" + formatNum(report.temp_coverage_80_pct, 1) + "%</strong></span>" +
      "<span>Width: <strong>" + formatNum(report.temp_interval_width_c, 2) + " °C</strong></span>" +
      "</div>" +
      "</div>" +
      rhBtCard +
      dpBtCard +
      "</div>" +
      "<div class='backtest-chart-box' id='backtest-chart-slot'></div>" +
      ablationsHtml +
      fprHtml +
      realEventHtml +
      "<div class='bt-section'>" +
      "<h3 class='bt-section-title'>Fault Scenario Replay and Pre Breach Early Warning Lead Times</h3>" +
      "<div class='table-scroll'>" +
      "<table class='swiss-table'>" +
      "<thead><tr><th>Fault Scenario</th><th>Status</th><th>Pre Breach Lead Time</th><th>Forecast Horizon Lead</th><th>Severity</th><th>Summary</th></tr></thead>" +
      "<tbody>" + scenarioRowsHtml + "</tbody>" +
      "</table>" +
      "</div>" +
      "</div>" +
      "<div class='bt-provenance'>Model: " + escapeHtml(formatModelName(report.model_used)) +
      " | Baseline: " + escapeHtml(formatModelName(report.baseline_model)) +
      " | Dataset: " + escapeHtml(cleanDisplayText(report.dataset_source)) +
      " | Weather: " + escapeHtml(cleanDisplayText(report.weather_source)) +
      " | Context " + report.context_steps + " steps, Horizon " + report.horizon_steps + " steps.</div>";

    window.CheesestralCharts.renderBacktestBarChart(byId("backtest-chart-slot"), report, humCap);
    renderBacktestExplorer();
  }

  function resolveImageUrl(explicitUrl, pathValue) {
    if (explicitUrl) return explicitUrl;
    if (!pathValue) return null;
    if (pathValue.startsWith("/api/") || pathValue.startsWith("/assets/") || pathValue.startsWith("/static/")) {
      return pathValue;
    }
    const parts = String(pathValue).split(/[\\/]/);
    const filename = parts[parts.length - 1];
    return filename ? "/api/rind-images/" + encodeURIComponent(filename) : null;
  }

  function renderRindAudits() {
    const box = byId("rind-result-box");
    const strip = byId("rind-history-strip");
    const historyList = byId("rind-history-list");
    if (!box) return;

    if (!state.rindAudits || state.rindAudits.length === 0) {
      box.innerHTML =
        "<div class='empty-state'>No rind audit loaded yet. Run the procedural sample or real CR IDB Day 18 versus Day 30 aging pair offline.</div>";
      strip.hidden = true;
      return;
    }

    let current = state.rindAudits.find((r) => r.id === state.selectedAuditId);
    if (!current) {
      current = state.rindAudits[0];
      state.selectedAuditId = current.id;
    }

    const beforeUrl = resolveImageUrl(current.image_before_url, current.image_before_path);
    const afterUrl = resolveImageUrl(current.image_after_url, current.image_after_path);
    const rawScore = typeof current.surface_change_score === "number" ? current.surface_change_score : 0;
    const scorePct = Math.round(Math.min(Math.max(rawScore, 0), 100));
    const scoreDisplay = rawScore.toFixed(1) + " / 100";

    const findings = Array.isArray(current.findings) && current.findings.length > 0
      ? current.findings.map((f) => "<li>" + escapeHtml(cleanDisplayText(f)) + "</li>").join("")
      : "<li>No notable surface anomaly flagged.</li>";

    const metricsObj = current.metrics && typeof current.metrics === "object" ? current.metrics : {};
    const metricPills = Object.keys(metricsObj)
      .slice(0, 6)
      .map((k) => {
        const v = metricsObj[k];
        const formatted = typeof v === "number" ? v.toFixed(2) : cleanDisplayText(v);
        return "<span class='metric-pill'>" + escapeHtml(cleanDisplayText(k)) + ": <strong>" + escapeHtml(formatted) + "</strong></span>";
      })
      .join("");

    const modeLabel = CAMERA_MODE_LABELS[current.camera_mode] || cleanDisplayText(current.camera_mode);
    const provLabel = PROVIDER_LABELS[current.provider_used] || cleanDisplayText(current.provider_used);
    byId("rind-provider-tag").textContent = provLabel;

    box.innerHTML =
      "<div class='rind-meta-badges'>" +
      "<span class='badge badge-info'>" + escapeHtml(current.batch_id) + "</span>" +
      "<span class='badge badge-info'>" + escapeHtml(modeLabel) + "</span>" +
      "<span class='badge badge-ok'>" + escapeHtml(provLabel) + "</span>" +
      "<span class='badge badge-info'>Day " + current.day_start + " to Day " + current.day_current + "</span>" +
      "</div>" +
      "<div class='rind-compare-grid'>" +
      "<div class='rind-image-frame'>" +
      "<div class='rind-image-caption'><span>Day " + current.day_start + " Baseline</span><span>Reference</span></div>" +
      (beforeUrl
        ? "<img src='" + escapeHtml(beforeUrl) + "' alt='Day " + current.day_start + " cheese rind photo'>"
        : "<div class='rind-image-placeholder'>No baseline photo attached</div>") +
      "</div>" +
      "<div class='rind-image-frame'>" +
      "<div class='rind-image-caption'><span>Day " + current.day_current + " Current</span><span>Inspected</span></div>" +
      (afterUrl
        ? "<img src='" + escapeHtml(afterUrl) + "' alt='Day " + current.day_current + " cheese rind photo'>"
        : "<div class='rind-image-placeholder'>Image unavailable</div>") +
      "</div>" +
      "</div>" +
      "<div class='score-bar-wrap'>" +
      "<div class='score-bar-header'>" +
      "<span class='mini-heading'>Surface Change Score</span>" +
      "<strong class='mono'>" + scoreDisplay + "</strong>" +
      "</div>" +
      "<div class='score-bar-track'><div class='score-bar-fill" + (scorePct >= 35 ? " high" : "") + "' style='width:" + Math.max(2, scorePct) + "%'></div></div>" +
      "</div>" +
      "<p class='alert-detail'><strong>Summary:</strong> " + escapeHtml(cleanDisplayText(current.summary)) + "</p>" +
      "<div><div class='mini-heading'>Findings</div><ul class='rind-findings'>" + findings + "</ul></div>" +
      (metricPills ? "<div class='rind-metrics-pills'>" + metricPills + "</div>" : "") +
      "<div class='disclaimer-box'>" + escapeHtml(cleanDisplayText(current.disclaimer)) + "</div>";

    strip.hidden = state.rindAudits.length <= 1;
    historyList.innerHTML = state.rindAudits
      .map((r) => {
        const cls = "history-chip" + (r.id === current.id ? " active" : "");
        return (
          "<button type='button' class='" + cls + "' data-audit-id='" + escapeHtml(r.id) + "'>" +
          escapeHtml(r.batch_id) + " | Day " + r.day_current + " | " + formatTime(r.created_at) +
          "</button>"
        );
      })
      .join("");

    historyList.querySelectorAll(".history-chip").forEach((btn) => {
      btn.addEventListener("click", function () {
        state.selectedAuditId = btn.getAttribute("data-audit-id");
        renderRindAudits();
      });
    });
  }

  function extractTelemetryPayload(payload) {
    const series =
      payload.telemetry ||
      payload.series ||
      payload.aggregated ||
      payload.points ||
      (Array.isArray(payload) ? payload : []);

    const rawSensors =
      payload.sensors ||
      payload.sensor_latest ||
      payload.per_sensor ||
      payload.latest_by_sensor ||
      [];

    let sensors = [];
    if (Array.isArray(rawSensors)) {
      sensors = rawSensors;
    } else if (rawSensors && typeof rawSensors === "object") {
      sensors = Object.keys(rawSensors).map((k) => Object.assign({ sensor_id: k }, rawSensors[k]));
    }

    const weather = payload.weather_covariates || payload.weather || [];
    return { series, sensors, weather };
  }

  async function loadHealthAndCaves() {
    const [healthRes, cavesRes] = await Promise.all([
      apiFetch("/api/health"),
      apiFetch("/api/caves"),
    ]);
    state.health = await healthRes.json();
    if (state.health && Array.isArray(state.health.available_models)) {
      const avail = new Set(state.health.available_models);
      const sel = byId("backend-select");
      const opt123 = sel.querySelector("option[value='timestral-123m']");
      const opt5 = sel.querySelector("option[value='timestral-5m']");
      if (opt123) opt123.disabled = !avail.has("mistralai/Timestral-123M");
      if (opt5) opt5.disabled = !avail.has("mistralai/Timestral-5M");
      if (state.backend === "timestral-123m" && !avail.has("mistralai/Timestral-123M")) {
        state.backend = "auto";
        sel.value = "auto";
      }
      if (state.backend === "timestral-5m" && !avail.has("mistralai/Timestral-5M")) {
        state.backend = "auto";
        sel.value = "auto";
      }
    }
    const caves = await cavesRes.json();
    if (Array.isArray(caves) && caves.length > 0) {
      state.caves = caves;
      const select = byId("cave-select");
      select.innerHTML = caves
        .map((c) => "<option value='" + escapeHtml(c.cave_id) + "'>" + escapeHtml(cleanDisplayText(c.name)) + "</option>")
        .join("");
      if (!state.currentCaveId || !caves.some((c) => c.cave_id === state.currentCaveId)) {
        state.currentCaveId = caves[0].cave_id;
      }
      select.value = state.currentCaveId;
      const activeCave = getCurrentCave();
      state.useWeatherCovariates = hasMatchedWeather(activeCave);
      state.showWeather = hasMatchedWeather(activeCave);
      syncSiteCapabilityControls();
    } else {
      throw new Error("No monitoring sites returned by API.");
    }
    updateStatusBadge();
  }

  function formatChannelChipBadge(info) {
    if (!info || typeof info !== "object") {
      return { text: "Unconfigured", cls: "badge-info" };
    }
    const mode = String(info.mode || "").toLowerCase();
    if (mode === "dry_run") return { text: "Dry Run", cls: "badge-warn" };
    if (mode === "disabled") return { text: "Disabled", cls: "badge-info" };
    if (info.configured || info.enabled || info.ready) return { text: "Ready", cls: "badge-ok" };
    return { text: "Standby", cls: "badge-info" };
  }

  function renderEdgeOps() {
    const status = state.edgeStatus;
    const tag = byId("edge-overall-tag");
    const ingBox = byId("edge-ingestion-chips");
    const hbBox = byId("edge-heartbeats");
    const chBox = byId("edge-channel-chips");
    const polBox = byId("edge-policy-strip");
    const delBody = byId("edge-deliveries-body");

    if (!status) {
      tag.textContent = "Edge API pending";
      tag.className = "panel-meta-tag";
      return;
    }

    const col = status.collector || status;
    const modbusReady = Boolean(col.modbus_host);
    const watchActive = Boolean(col.watch_dir);
    const staleMin = col.stale_sensor_minutes ?? status.stale_sensor_minutes ?? 15;
    const gwMin = col.gateway_offline_minutes ?? status.gateway_offline_minutes ?? 30;
    tag.textContent = "Watchdog " + staleMin + " min | " + (status.recent_delivery_count ?? state.edgeDeliveries.length) + " deliveries";
    tag.className = "panel-meta-tag tag-ok";

    ingBox.innerHTML =
      "<div class='edge-chip'><span class='edge-chip-label'>Modbus TCP</span><span class='badge " + (modbusReady ? "badge-ok" : "badge-info") + "'>" + (modbusReady ? "Configured" : "Standby") + "</span></div>" +
      "<div class='edge-chip'><span class='edge-chip-label'>Watched Folder</span><span class='badge " + (watchActive ? "badge-ok" : "badge-info") + "'>" + (watchActive ? "Ready" : "Off") + "</span></div>" +
      "<div class='edge-chip'><span class='edge-chip-label'>HTTP Push API</span><span class='badge badge-ok'>Active</span></div>" +
      "<div class='edge-chip'><span class='edge-chip-label'>Stale Sensor Watchdog</span><span class='badge badge-ok'>" + staleMin + " / " + gwMin + " min</span></div>";

    const rawHb = Array.isArray(status.heartbeats) ? status.heartbeats : [];
    const siteHb = rawHb.filter((h) => !h.cave_id || h.cave_id === state.currentCaveId);
    if (siteHb.length === 0) {
      hbBox.innerHTML = "<div class='empty-state'>Click Run Watchdog Check to evaluate probe heartbeats.</div>";
    } else {
      hbBox.innerHTML = siteHb
        .map((h) => {
          const st = String(h.status || "online").toLowerCase();
          const bCls = st === "online" ? "badge-ok" : st === "stale" ? "badge-warn" : "badge-crit";
          const bLabel = st === "online" ? "Online" : st === "stale" ? "Stale" : "Offline";
          const age = typeof h.age_minutes === "number" && Number.isFinite(h.age_minutes)
            ? h.age_minutes.toFixed(1) + " min ago"
            : "Age pending";
          return (
            "<div class='heartbeat-card'>" +
            "<div class='heartbeat-card-top'><span class='sensor-id'>" + escapeHtml(h.sensor_id) + "</span><span class='badge " + bCls + "'>" + bLabel + "</span></div>" +
            "<div class='heartbeat-meta'>" + age + "</div>" +
            "</div>"
          );
        })
        .join("");
    }

    const channels = status.channels || {};
    chBox.innerHTML = ["local_relay", "gsm_sms", "smtp", "webhook"]
      .map((key) => {
        const b = formatChannelChipBadge(channels[key]);
        return (
          "<div class='edge-chip'><span class='edge-chip-label'>" +
          escapeHtml(CHANNEL_LABELS[key] || cleanDisplayText(key)) +
          "</span><span class='badge " + b.cls + "'>" + b.text + "</span></div>"
        );
      })
      .join("");

    const pol = status.policy || {};
    const cd = pol.cooldown_minutes ?? 30;
    const esc = pol.escalation_minutes ?? 30;
    const qh = typeof pol.quiet_hours === "string"
      ? cleanDisplayText(pol.quiet_hours)
      : (pol.quiet_start_hour ?? 22) + ":00 to " + (pol.quiet_end_hour ?? 6) + ":00";
    polBox.innerHTML =
      "<span class='policy-item'>Cooldown: <strong>" + escapeHtml(cd) + " min</strong></span>" +
      "<span class='policy-item'>Escalation: <strong>" + escapeHtml(esc) + " min</strong></span>" +
      "<span class='policy-item'>Quiet Hours: <strong>" + escapeHtml(qh) + "</strong></span>" +
      "<span class='policy-item policy-safe'><strong>Simulated Alerts Blocked</strong></span>";

    const deliveries = state.edgeDeliveries || [];
    if (deliveries.length === 0) {
      delBody.innerHTML = "<tr><td colspan='5' class='mono'>No notification deliveries logged yet.</td></tr>";
    } else {
      delBody.innerHTML = deliveries
        .map((d) => {
          const st = String(d.status || "dry_run");
          const sCls = st === "sent" ? "badge-ok" : st === "dry_run" ? "badge-warn" : st === "failed" || st === "blocked_simulated" ? "badge-crit" : "badge-info";
          const stLabel = cleanDisplayText(st);
          const chLabel = CHANNEL_LABELS[d.channel] || cleanDisplayText(d.channel);
          return (
            "<tr>" +
            "<td class='mono'>" + formatTime(d.created_at) + "</td>" +
            "<td>" + escapeHtml(chLabel) + "</td>" +
            "<td class='mono'>" + escapeHtml(cleanDisplayText(d.recipient || "local")) + "</td>" +
            "<td><span class='badge " + sCls + "'>" + escapeHtml(stLabel) + "</span></td>" +
            "<td>" + escapeHtml(cleanDisplayText(d.detail || "")) + "</td>" +
            "</tr>"
          );
        })
        .join("");
    }
  }

  async function loadEdgeData() {
    if (!state.currentCaveId) return;
    const cid = encodeURIComponent(state.currentCaveId);
    try {
      const [statusRes, delRes] = await Promise.all([
        fetch("/api/edge/status"),
        fetch("/api/edge/deliveries?cave_id=" + cid + "&limit=25"),
      ]);
      if (statusRes.ok) {
        state.edgeStatus = await statusRes.json();
      }
      if (delRes.ok) {
        const list = await delRes.json();
        state.edgeDeliveries = Array.isArray(list) ? list : [];
      }
    } catch (_) {
      // Keep UI functional even if edge routes are unavailable
    }
    renderEdgeOps();
  }

  async function runWatchdogCheck() {
    if (!state.currentCaveId) return;
    const btn = byId("run-watchdog-btn");
    btn.disabled = true;
    btn.textContent = "Checking Probes";
    try {
      const res = await apiFetch("/api/edge/watchdog/check", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          cave_id: state.currentCaveId,
          dispatch: false,
          use_latest_anchor: true,
        }),
      });
      const payload = await res.json();
      if (!state.edgeStatus) state.edgeStatus = {};
      if (Array.isArray(payload.heartbeats)) {
        const others = (Array.isArray(state.edgeStatus.heartbeats) ? state.edgeStatus.heartbeats : []).filter(
          (h) => h.cave_id && h.cave_id !== state.currentCaveId
        );
        state.edgeStatus.heartbeats = others.concat(payload.heartbeats);
      }
      if (Array.isArray(payload.alerts) && payload.alerts.length > 0) {
        const cid = encodeURIComponent(state.currentCaveId);
        const alertRes = await fetch("/api/caves/" + cid + "/alerts");
        if (alertRes.ok) {
          const freshAlerts = await alertRes.json();
          if (Array.isArray(freshAlerts)) state.alerts = freshAlerts;
          renderAlerts();
          renderKpis();
        }
      }
      renderEdgeOps();
      showBanner("Watchdog check complete across " + (payload.heartbeats ? payload.heartbeats.length : 0) + " probes.", "ok");
    } catch (err) {
      showBanner("Watchdog check failed: " + err.message, "error");
    } finally {
      btn.disabled = false;
      btn.textContent = "Run Watchdog Check";
    }
  }

  async function pushLiveReading(evt) {
    evt.preventDefault();
    if (!state.currentCaveId) return;
    const btn = byId("push-reading-btn");
    const statusEl = byId("push-reading-status");
    const sensorId = byId("push-sensor-id").value.trim();
    const tempVal = parseFloat(byId("push-temp-c").value);
    const ampsRaw = byId("push-amps").value.trim();
    if (!sensorId || !Number.isFinite(tempVal)) {
      statusEl.className = "inline-status error";
      statusEl.textContent = "Enter a valid sensor ID and temperature.";
      return;
    }

    const body = {
      sensor_id: sensorId,
      temperature_c: tempVal,
    };
    if (ampsRaw !== "") {
      const ampsVal = parseFloat(ampsRaw);
      if (Number.isFinite(ampsVal)) body.compressor_amps = ampsVal;
    }

    btn.disabled = true;
    statusEl.className = "inline-status";
    statusEl.textContent = "Pushing live reading.";
    try {
      const cid = encodeURIComponent(state.currentCaveId);
      const res = await apiFetch("/api/caves/" + cid + "/telemetry/push", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const result = await res.json();
      statusEl.className = "inline-status ok";
      statusEl.textContent =
        "Pushed " + result.ingested_rows + " reading (" + sensorId + "). Resolved offline alerts: " + (result.resolved_offline_alerts || 0) + ".";
      await loadCaveData();
      await loadEdgeData();
    } catch (err) {
      statusEl.className = "inline-status error";
      statusEl.textContent = "Push failed: " + err.message;
    } finally {
      btn.disabled = false;
    }
  }

  async function sendTestNotification() {
    if (!state.currentCaveId) return;
    const btn = byId("test-notify-btn");
    const statusEl = byId("edge-notify-status");
    btn.disabled = true;
    statusEl.className = "inline-status";
    statusEl.textContent = "Dispatching dry run test alert.";
    try {
      const res = await apiFetch("/api/edge/notify/test", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          cave_id: state.currentCaveId,
          dry_run: true,
        }),
      });
      const payload = await res.json();
      const count = Array.isArray(payload.deliveries) ? payload.deliveries.length : 0;
      statusEl.className = "inline-status ok";
      statusEl.textContent = "Dry run recorded across " + count + " outbound channels.";
      await loadEdgeData();
    } catch (err) {
      statusEl.className = "inline-status error";
      statusEl.textContent = "Test alert failed: " + err.message;
    } finally {
      btn.disabled = false;
    }
  }

  async function loadCaveData() {
    if (!state.currentCaveId) return;
    const cid = encodeURIComponent(state.currentCaveId);
    const hasRindUi = Boolean(byId("rind-result-box"));
    const fetches = [
      apiFetch("/api/caves/" + cid + "/telemetry?hours=168"),
      apiFetch("/api/caves/" + cid + "/alerts"),
    ];
    if (hasRindUi) {
      fetches.push(apiFetch("/api/caves/" + cid + "/rind-audits"));
    }
    const [telRes, alertsRes, rindRes] = await Promise.all(fetches);

    const telPayload = await telRes.json();
    const parsed = extractTelemetryPayload(telPayload);
    state.telemetrySeries = parsed.series;
    state.sensors = parsed.sensors;
    state.weatherSeries = hasMatchedWeather(getCurrentCave()) ? parsed.weather : [];

    if (state.sensors.length > 0) {
      byId("push-sensor-id").value = state.sensors[0].sensor_id;
    }

    const alertsPayload = await alertsRes.json();
    state.alerts = Array.isArray(alertsPayload) ? alertsPayload : [];

    if (rindRes) {
      const rindPayload = await rindRes.json();
      state.rindAudits = Array.isArray(rindPayload) ? rindPayload : [];
      state.selectedAuditId = state.rindAudits.length > 0 ? state.rindAudits[0].id : null;
    } else {
      state.rindAudits = [];
      state.selectedAuditId = null;
    }

    syncSiteCapabilityControls();
    renderKpis();
    renderSensors();
    renderAlerts();
    renderRindAudits();
    renderForecastChart();
    loadEdgeData();
    loadIclData();
  }

  async function loadIclData() {
    if (!state.currentCaveId) return;
    const cid = encodeURIComponent(state.currentCaveId);
    const tag = byId("icl-status-tag");
    try {
      const [statusRes, labelsRes] = await Promise.all([
        fetch("/api/icl/status"),
        fetch("/api/caves/" + cid + "/event-labels"),
      ]);
      if (statusRes.ok) {
        state.iclStatus = await statusRes.json();
      }
      if (labelsRes.ok) {
        const list = await labelsRes.json();
        state.iclLabels = Array.isArray(list) ? list : [];
      }
    } catch (_) {
      // Keep dashboard functional if ICL routes are unreachable
    }
    if (state.iclStatus && state.iclStatus.available) {
      tag.textContent = "Timestral Ops v" + (state.iclStatus.version || "0.1.0") + " Ready";
      tag.className = "panel-meta-tag tag-ok";
    } else {
      tag.textContent = "Timestral Ops Optional (Not Installed)";
      tag.className = "panel-meta-tag";
    }
    renderIclLabels();
  }

  function renderIclImputation() {
    const report = state.iclReport;
    const summaryEl = byId("icl-imputation-summary");
    const chartEl = byId("icl-imputation-chart");
    const tooltipEl = byId("icl-imputation-tooltip");
    const truthLegend = byId("icl-legend-truth");
    if (truthLegend) {
      truthLegend.hidden = !(report && report.simulated_gap);
    }
    if (window.CheesestralCharts && window.CheesestralCharts.renderImputationChart) {
      window.CheesestralCharts.renderImputationChart(chartEl, report, tooltipEl, {
        title: t("chart_ops_title"),
        simulatedGap: t("sim_gap"),
        sensorDropout: t("real_gap"),
        measured: t("leg_measured"),
        missing: t("missing_reading"),
        bidir: t("leg_bidir"),
        band: t("leg_p10_p90"),
        linear: t("leg_linear"),
        truth: t("leg_truth"),
      });
    }
    if (!report) {
      summaryEl.hidden = true;
      return;
    }
    const gaps = Array.isArray(report.gaps) ? report.gaps : [];
    const first = gaps.find((g) => g.metric === "temperature_c") || gaps[0];
    const items = [
      "<div class='bt-sum-cell'><span class='bt-sum-label'>" + (state.lang === "fr" ? "Coupures" : "Gaps") + "</span><span class='bt-sum-value'>" + gaps.length + "</span></div>",
      "<div class='bt-sum-cell'><span class='bt-sum-label'>" + (state.lang === "fr" ? "Latence" : "Latency") + "</span><span class='bt-sum-value'>" + Number(report.inference_ms || 0).toFixed(1) + " ms</span></div>",
    ];
    if (first) {
      if (typeof first.bidirectional_mae === "number" && typeof first.linear_mae === "number") {
        items.push(
          "<div class='bt-sum-cell'><span class='bt-sum-label'>Bidir MAE</span><span class='bt-sum-value'>" + first.bidirectional_mae.toFixed(3) + " °C</span></div>",
          "<div class='bt-sum-cell'><span class='bt-sum-label'>Linear MAE</span><span class='bt-sum-value'>" + first.linear_mae.toFixed(3) + " °C</span></div>"
        );
      }
      const riskText = first.excursion_risk_p90 ? t("status_risk") : t("status_within");
      items.push(
        "<div class='bt-sum-cell'><span class='bt-sum-label'>" + (state.lang === "fr" ? "Statut" : "Status") + "</span><span class='bt-sum-value'>" + escapeHtml(riskText) + "</span></div>"
      );
    }
    summaryEl.innerHTML = items.join("");
    summaryEl.hidden = false;
  }

  function renderIclLabels() {
    const body = byId("icl-labels-body");
    const sumEl = byId("icl-labels-summary");
    const detailsEl = byId("icl-labels-details");
    const rows = state.iclLabels || [];
    if (sumEl) {
      sumEl.textContent = (state.lang === "fr" ? "Étiquettes enregistrées (" : "Saved event labels (") + rows.length + ")";
    }
    if (detailsEl && rows.length > 0 && !detailsEl.hasAttribute("data-user-toggled")) {
      detailsEl.open = true;
    }
    if (rows.length === 0) {
      body.innerHTML = "<tr><td colspan='4' class='mono'>No labeled windows stored yet.</td></tr>";
      return;
    }
    body.innerHTML = rows
      .map((r) => {
        const lbl = cleanDisplayText(r.label);
        const src = r.source === "dataset_bootstrap" ? "Bootstrap" : "Operator";
        return (
          "<tr>" +
          "<td><span class='badge badge-info'>" + escapeHtml(lbl) + "</span></td>" +
          "<td class='mono'>" + formatTime(r.start_ts) + "</td>" +
          "<td>" + escapeHtml(src) + "</td>" +
          "<td><button type='button' class='btn btn-secondary btn-compact icl-del-btn' data-label-id='" + escapeHtml(r.id) + "'>Delete</button></td>" +
          "</tr>"
        );
      })
      .join("");

    body.querySelectorAll(".icl-del-btn").forEach((btn) => {
      btn.addEventListener("click", async function () {
        const id = btn.getAttribute("data-label-id");
        if (!id || !state.currentCaveId) return;
        const cid = encodeURIComponent(state.currentCaveId);
        const res = await fetch("/api/caves/" + cid + "/event-labels/" + encodeURIComponent(id), {
          method: "DELETE",
        });
        if (res.ok) {
          await loadIclData();
        }
      });
    });
  }

  function renderIclClassification() {
    const box = byId("icl-classify-result");
    const sparkBox = byId("icl-window-sparkline");
    const res = state.iclClassification;
    if (window.CheesestralCharts && window.CheesestralCharts.renderWindowSparkline) {
      window.CheesestralCharts.renderWindowSparkline(sparkBox, state.telemetrySeries, {
        cave: getCurrentCave(),
        title: t("spark_title"),
      });
    }
    if (!res) {
      box.hidden = true;
      return;
    }
    const probs = res.probabilities && typeof res.probabilities === "object" ? res.probabilities : {};
    const sortedKeys = Object.keys(probs).sort((a, b) => Number(probs[b]) - Number(probs[a]));
    const bars = sortedKeys
      .map((k, idx) => {
        const pct = Math.max(0, Math.min(100, Number(probs[k]) * 100));
        const isTop = idx === 0;
        const rowCls = isTop ? "icl-prob-row is-top" : "icl-prob-row";
        const fillCls = isTop ? "icl-prob-fill is-top" : "icl-prob-fill is-secondary";
        return (
          "<div class='" + rowCls + "'>" +
          "<span>" + escapeHtml(cleanDisplayText(k)) + "</span>" +
          "<div class='icl-prob-track'><div class='" + fillCls + "' style='width:" + pct.toFixed(1) + "%'></div></div>" +
          "<span>" + pct.toFixed(1) + "%</span>" +
          "</div>"
        );
      })
      .join("");
    box.innerHTML =
      "<div class='rind-meta-badges'>" +
      "<span class='badge badge-ok'>Predicted: " + escapeHtml(cleanDisplayText(res.predicted_label)) + "</span>" +
      "<span class='badge badge-info'>Confidence: " + (Number(res.confidence || 0) * 100).toFixed(1) + "%</span>" +
      "<span class='badge badge-info'>LOO Acc: " + (Number(res.loo_accuracy || 0) * 100).toFixed(1) + "%</span>" +
      "<span class='badge badge-info'>" + Number(res.inference_ms || 0).toFixed(1) + " ms</span>" +
      "</div>" +
      bars +
      "<div class='disclaimer-box'>" + escapeHtml(cleanDisplayText(res.advisory_note || "")) + "</div>";
    box.hidden = false;
  }

  async function runIclImputation(simulateGapSteps) {
    if (!state.currentCaveId) return;
    const statusEl = byId("icl-imputation-status");
    const scanBtn = byId("icl-scan-btn");
    const demoBtn = byId("icl-demo-btn");
    scanBtn.disabled = true;
    demoBtn.disabled = true;
    statusEl.className = "inline-status";
    statusEl.textContent = simulateGapSteps
      ? "Running bidirectional outage demo."
      : "Scanning telemetry for real missing spans.";
    try {
      const cid = encodeURIComponent(state.currentCaveId);
      const body = { min_gap_steps: 2 };
      if (simulateGapSteps) body.simulate_gap_steps = simulateGapSteps;
      const res = await apiFetch("/api/caves/" + cid + "/impute-gaps", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      state.iclReport = await res.json();
      renderIclImputation();
      statusEl.className = "inline-status ok";
      statusEl.textContent = "Completed diagnostic reconstruction in " + Number(state.iclReport.inference_ms || 0).toFixed(1) + " ms.";
    } catch (err) {
      statusEl.className = "inline-status error";
      statusEl.textContent = "Imputation failed: " + err.message;
    } finally {
      scanBtn.disabled = false;
      demoBtn.disabled = false;
    }
  }

  async function bootstrapIclLabels() {
    if (!state.currentCaveId) return;
    const statusEl = byId("icl-tagger-status");
    const btn = byId("icl-bootstrap-btn");
    btn.disabled = true;
    statusEl.className = "inline-status";
    statusEl.textContent = "Seeding event labels from real site logs.";
    try {
      const cid = encodeURIComponent(state.currentCaveId);
      const res = await apiFetch("/api/caves/" + cid + "/event-labels/bootstrap", { method: "POST" });
      const payload = await res.json();
      state.iclLabels = Array.isArray(payload.labels) ? payload.labels : [];
      renderIclLabels();
      statusEl.className = "inline-status ok";
      statusEl.textContent = "Seeded " + (payload.bootstrapped || 0) + " windows (" + (payload.total || 0) + " total saved).";
    } catch (err) {
      statusEl.className = "inline-status error";
      statusEl.textContent = "Bootstrap failed: " + err.message;
    } finally {
      btn.disabled = false;
    }
  }

  async function saveLatestEventLabel(evt) {
    evt.preventDefault();
    if (!state.currentCaveId) return;
    const statusEl = byId("icl-tagger-status");
    const series = state.telemetrySeries || [];
    if (series.length < 2) {
      statusEl.className = "inline-status error";
      statusEl.textContent = "Telemetry history is too short to tag a window.";
      return;
    }
    const endPt = series[series.length - 1];
    const startPt = series[Math.max(0, series.length - 32)];
    const label = byId("icl-label-select").value;
    const notes = byId("icl-label-notes").value.trim() || null;
    try {
      const cid = encodeURIComponent(state.currentCaveId);
      await apiFetch("/api/caves/" + cid + "/event-labels", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          label,
          start_ts: startPt.timestamp,
          end_ts: endPt.timestamp,
          notes,
        }),
      });
      byId("icl-label-notes").value = "";
      statusEl.className = "inline-status ok";
      statusEl.textContent = "Saved operator tag: " + cleanDisplayText(label) + ".";
      await loadIclData();
    } catch (err) {
      statusEl.className = "inline-status error";
      statusEl.textContent = "Failed to save label: " + err.message;
    }
  }

  async function classifyLatestWindow() {
    if (!state.currentCaveId) return;
    const statusEl = byId("icl-tagger-status");
    const btn = byId("icl-classify-btn");
    btn.disabled = true;
    statusEl.className = "inline-status";
    statusEl.textContent = "Running frozen Timestral LOO Ridge classification.";
    try {
      const cid = encodeURIComponent(state.currentCaveId);
      const res = await apiFetch("/api/caves/" + cid + "/classify-window", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ window_steps: 32 }),
      });
      state.iclClassification = await res.json();
      renderIclClassification();
      statusEl.className = "inline-status ok";
      statusEl.textContent = "Classified window in " + Number(state.iclClassification.inference_ms || 0).toFixed(1) + " ms.";
    } catch (err) {
      statusEl.className = "inline-status error";
      statusEl.textContent = "Classification failed: " + err.message;
    } finally {
      btn.disabled = false;
    }
  }

  async function autoLoadBacktest() {
    const caveIdAtStart = state.currentCaveId;
    if (!caveIdAtStart) return;
    const cid = encodeURIComponent(caveIdAtStart);
    try {
      const latestRes = await fetch("/api/caves/" + cid + "/backtest/latest");
      if (latestRes.ok) {
        const cached = await latestRes.json();
        if (cached && cached.cave_id === caveIdAtStart && state.currentCaveId === caveIdAtStart) {
          state.backtestReport = cached;
          state.btWindow = cached.window_traces && cached.window_traces.length > 0 ? String(cached.window_traces[0].window_index) : "all";
          renderBacktest(cached);
          return;
        }
      }
      // Run a fast initial 4 window backtest so visual explorer renders immediately
      const runBackend = state.backend === "timestral-5m" || state.backend === "timestral-123m" ? "auto" : state.backend;
      const runRes = await fetch("/api/caves/" + cid + "/backtest", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ backend: runBackend, windows: 4 }),
      });
      if (runRes.ok && state.currentCaveId === caveIdAtStart) {
        const fresh = await runRes.json();
        state.backtestReport = fresh;
        state.btWindow = fresh.window_traces && fresh.window_traces.length > 0 ? String(fresh.window_traces[0].window_index) : "all";
        renderBacktest(fresh);
      }
    } catch (_) {
      // Non blocking background load; user can still trigger manually
    }
  }

  function formatIntervalShort(seconds) {
    const sec = Math.max(60, Number(seconds || 3600));
    if (sec % 3600 === 0) return String(Math.round(sec / 3600)) + "h";
    if (sec % 60 === 0) return String(Math.round(sec / 60)) + "m";
    return String(sec) + "s";
  }

  function updateAutoForecastPill() {
    const pill = byId("auto-forecast-pill");
    const txt = byId("auto-forecast-text");
    if (!pill || !txt) return;
    pill.classList.remove("is-updating", "is-sim");
    if (state.forecastInFlight) {
      pill.classList.add("is-updating");
      txt.textContent = t("auto_updating");
      return;
    }
    if (state.simulatedForecast) {
      pill.classList.add("is-sim");
      txt.textContent = t("auto_sim");
      return;
    }
    const base = t("auto_every") + " " + formatIntervalShort(state.autoForecastIntervalSec);
    if (state.nextForecastAt) {
      const msLeft = Date.parse(state.nextForecastAt) - Date.now();
      if (Number.isFinite(msLeft)) {
        if (msLeft <= 0) {
          txt.textContent = base + " | " + t("auto_due");
          return;
        }
        const minsLeft = Math.max(1, Math.ceil(msLeft / 60000));
        const unitStr = state.lang === "fr" ? minsLeft + " min" : minsLeft + "m";
        txt.textContent = base + " | " + t("auto_next") + " " + unitStr;
        return;
      }
    }
    txt.textContent = base;
  }

  function startAutoForecastLoop() {
    if (state.autoForecastTimer) {
      clearInterval(state.autoForecastTimer);
      state.autoForecastTimer = null;
    }
    if (state.autoCountdownTimer) {
      clearInterval(state.autoCountdownTimer);
      state.autoCountdownTimer = null;
    }
    const intervalSec = Math.max(60, Number(state.autoForecastIntervalSec || 3600));
    state.autoForecastTimer = setInterval(async () => {
      if (!state.currentCaveId || state.simulatedForecast || state.forecastInFlight) return;
      try {
        await loadCaveData();
        await loadLatestForecast();
      } catch (_) {
        // Non blocking background refresh
      }
    }, intervalSec * 1000);
    state.autoCountdownTimer = setInterval(updateAutoForecastPill, 30000);
    updateAutoForecastPill();
  }

  async function loadLatestForecast() {
    if (!state.currentCaveId) return;
    const btn = byId("run-forecast-btn");
    state.forecastInFlight = true;
    if (btn) {
      btn.disabled = true;
      btn.classList.add("is-spinning");
    }
    updateAutoForecastPill();
    try {
      const cid = encodeURIComponent(state.currentCaveId);
      const res = await apiFetch("/api/caves/" + cid + "/forecast/latest");
      const payload = await res.json();
      state.forecast = payload.forecast || payload;
      state.simulatedForecast = false;
      state.simulatedAlerts = [];
      if (Array.isArray(payload.alerts)) {
        state.alerts = payload.alerts;
      }
      state.lastForecastAt = payload.generated_at || null;
      state.nextForecastAt = payload.next_refresh_at || null;
      if (typeof payload.auto_forecast_interval_seconds === "number" && payload.auto_forecast_interval_seconds > 0) {
        state.autoForecastIntervalSec = payload.auto_forecast_interval_seconds;
      }
      updateStatusBadge();
      renderKpis();
      renderForecastChart();
      renderAlerts();
      renderSensors();
      hideBanner();
    } catch (err) {
      showBanner("Automatic forecast failed: " + err.message, "error");
    } finally {
      state.forecastInFlight = false;
      if (btn) {
        btn.disabled = false;
        btn.classList.remove("is-spinning");
      }
      updateAutoForecastPill();
    }
  }

  async function runForecast() {
    if (!state.currentCaveId) return;
    const btn = byId("run-forecast-btn");
    state.forecastInFlight = true;
    if (btn) {
      btn.disabled = true;
      btn.classList.add("is-spinning");
    }
    updateAutoForecastPill();
    try {
      const cave = getCurrentCave();
      const useCovariates = hasMatchedWeather(cave) ? state.useWeatherCovariates : false;
      const isLightweight = state.backend === "timestral-5m";
      const isLarge = state.backend === "timestral-123m";
      const modelId = isLarge
        ? "mistralai/Timestral-123M"
        : isLightweight
        ? "mistralai/Timestral-5M"
        : null;
      const cid = encodeURIComponent(state.currentCaveId);
      const res = await apiFetch("/api/caves/" + cid + "/forecast", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          horizon_hours: state.horizonHours,
          backend: isLightweight || isLarge ? "auto" : state.backend,
          model_id: modelId,
          scenario: state.scenario,
          use_weather_covariates: useCovariates,
        }),
      });
      const payload = await res.json();
      state.forecast = payload.forecast || payload;

      const isSim = Boolean(payload.simulated) || state.scenario !== "none";
      if (isSim) {
        state.simulatedForecast = true;
        state.simulatedAlerts = Array.isArray(payload.alerts)
          ? payload.alerts.map((a) => Object.assign({}, a, { simulated: true }))
          : [];
      } else {
        state.simulatedForecast = false;
        state.simulatedAlerts = [];
        const nowIso = new Date().toISOString();
        state.lastForecastAt = nowIso;
        state.nextForecastAt = new Date(Date.now() + state.autoForecastIntervalSec * 1000).toISOString();
        const alertRes = await apiFetch("/api/caves/" + cid + "/alerts");
        const freshAlerts = await alertRes.json();
        state.alerts = Array.isArray(freshAlerts) ? freshAlerts : [];
      }

      updateStatusBadge();
      renderKpis();
      renderForecastChart();
      renderAlerts();
      renderSensors();
      hideBanner();
    } catch (err) {
      showBanner("Forecast failed: " + err.message, "error");
    } finally {
      state.forecastInFlight = false;
      if (btn) {
        btn.disabled = false;
        btn.classList.remove("is-spinning");
      }
      updateAutoForecastPill();
    }
  }

  async function runBacktest() {
    if (!state.currentCaveId) return;
    const btn = byId("run-backtest-btn");
    const windows = parseInt(byId("backtest-windows-select").value, 10) || 8;
    btn.disabled = true;
    btn.textContent = "Running Benchmark";
    try {
      const cid = encodeURIComponent(state.currentCaveId);
      const runBackend = state.backend === "timestral-5m" || state.backend === "timestral-123m" ? "auto" : state.backend;
      const res = await apiFetch("/api/caves/" + cid + "/backtest", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ backend: runBackend, windows }),
      });
      state.backtestReport = await res.json();
      state.btWindow = state.backtestReport.window_traces && state.backtestReport.window_traces.length > 0
        ? String(state.backtestReport.window_traces[0].window_index)
        : "all";
      renderBacktest(state.backtestReport);
      showBanner("Backtest complete using " + formatModelName(state.backtestReport.model_used) + ".", "ok");
    } catch (err) {
      showBanner("Backtest failed: " + err.message, "error");
    } finally {
      btn.disabled = false;
      btn.textContent = "Run Backtest";
    }
  }

  async function exportPdf() {
    if (!state.currentCaveId) return;
    const btn = byId("export-pdf-btn");
    btn.disabled = true;
    try {
      const cid = encodeURIComponent(state.currentCaveId);
      const res = await apiFetch("/api/caves/" + cid + "/compliance/pdf?days=7");
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "cheesestral-haccp-" + state.currentCaveId + ".pdf";
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1500);
      showBanner("HACCP compliance PDF downloaded.", "ok");
    } catch (err) {
      showBanner("PDF export failed: " + err.message, "error");
    } finally {
      btn.disabled = false;
    }
  }

  async function uploadCsv(evt) {
    evt.preventDefault();
    if (!state.currentCaveId) return;
    const fileInput = byId("csv-file-input");
    const formatSel = byId("csv-format-select");
    const statusEl = byId("csv-upload-status");
    const btn = byId("csv-upload-btn");

    if (!fileInput.files || fileInput.files.length === 0) {
      statusEl.className = "inline-status error";
      statusEl.textContent = "Select a CSV or JSON file first.";
      return;
    }

    const formData = new FormData();
    formData.append("file", fileInput.files[0]);
    formData.append("format", formatSel.value);

    btn.disabled = true;
    statusEl.className = "inline-status";
    statusEl.textContent = "Importing logger readings.";

    try {
      const cid = encodeURIComponent(state.currentCaveId);
      const res = await apiFetch("/api/caves/" + cid + "/ingest-csv", {
        method: "POST",
        body: formData,
      });
      const result = await res.json();
      const sensors = Array.isArray(result.sensor_ids) ? result.sensor_ids.join(", ") : "";
      statusEl.className = "inline-status ok";
      statusEl.textContent = "Imported " + result.ingested_rows + " rows (" + sensors + ").";
      fileInput.value = "";
      await loadCaveData();
    } catch (err) {
      statusEl.className = "inline-status error";
      statusEl.textContent = "Import failed: " + err.message;
    } finally {
      btn.disabled = false;
    }
  }

  async function runSampleRindInspection(sampleSet) {
    if (!state.currentCaveId) return;
    const procBtn = byId("run-sample-rind-btn");
    const crBtn = byId("run-cridb-rind-btn");
    const statusEl = byId("rind-status");
    procBtn.disabled = true;
    crBtn.disabled = true;
    const isCridb = sampleSet === "cridb";
    statusEl.className = "inline-status";
    statusEl.textContent = isCridb ? "Running real CR IDB Day 18 versus Day 30 comparison." : "Running procedural sample comparison.";
    try {
      const cid = encodeURIComponent(state.currentCaveId);
      const payload = {
        batch_id: isCridb ? "CRIDB_WHEEL_01" : (byId("rind-batch-input").value.trim() || "BATCH_001"),
        camera_mode: byId("rind-mode-select").value,
        day_start: isCridb ? 18 : (parseInt(byId("rind-day-start").value, 10) || 1),
        day_current: isCridb ? 30 : (parseInt(byId("rind-day-current").value, 10) || 21),
        provider: byId("rind-provider-select").value,
        use_sample: true,
        sample_set: isCridb ? "cridb" : "procedural",
      };
      const res = await apiFetch("/api/caves/" + cid + "/rind-audits", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const audit = await res.json();
      state.rindAudits.unshift(audit);
      state.selectedAuditId = audit.id;
      renderRindAudits();
      statusEl.className = "inline-status ok";
      statusEl.textContent =
        (isCridb ? "CR IDB real wheel inspection" : "Sample inspection") +
        " saved using " + (PROVIDER_LABELS[audit.provider_used] || cleanDisplayText(audit.provider_used)) + ".";
    } catch (err) {
      statusEl.className = "inline-status error";
      statusEl.textContent = "Inspection failed: " + err.message;
    } finally {
      procBtn.disabled = false;
      crBtn.disabled = false;
    }
  }

  async function runCustomRindUpload(evt) {
    evt.preventDefault();
    if (!state.currentCaveId) return;
    const afterInput = byId("rind-after-file");
    const beforeInput = byId("rind-before-file");
    const btn = byId("run-custom-rind-btn");
    const statusEl = byId("rind-status");

    if (!afterInput.files || afterInput.files.length === 0) {
      statusEl.className = "inline-status error";
      statusEl.textContent = "Select a Day N photo before running inspection.";
      return;
    }

    const fd = new FormData();
    fd.append("batch_id", byId("rind-batch-input").value.trim() || "BATCH_001");
    fd.append("camera_mode", byId("rind-mode-select").value);
    fd.append("day_start", String(parseInt(byId("rind-day-start").value, 10) || 1));
    fd.append("day_current", String(parseInt(byId("rind-day-current").value, 10) || 21));
    fd.append("provider", byId("rind-provider-select").value);
    if (beforeInput.files && beforeInput.files.length > 0) {
      fd.append("image_before", beforeInput.files[0]);
    }
    fd.append("image_after", afterInput.files[0]);

    btn.disabled = true;
    statusEl.className = "inline-status";
    statusEl.textContent = "Analyzing uploaded rind images.";

    try {
      const cid = encodeURIComponent(state.currentCaveId);
      const res = await apiFetch("/api/caves/" + cid + "/rind-audits", {
        method: "POST",
        body: fd,
      });
      const audit = await res.json();
      state.rindAudits.unshift(audit);
      state.selectedAuditId = audit.id;
      renderRindAudits();
      beforeInput.value = "";
      afterInput.value = "";
      statusEl.className = "inline-status ok";
      statusEl.textContent = "Custom inspection saved using " + (PROVIDER_LABELS[audit.provider_used] || cleanDisplayText(audit.provider_used)) + ".";
    } catch (err) {
      statusEl.className = "inline-status error";
      statusEl.textContent = "Upload inspection failed: " + err.message;
    } finally {
      btn.disabled = false;
    }
  }

  function wireEvents() {
    byId("banner-close-btn").addEventListener("click", hideBanner);
    byId("export-pdf-btn").addEventListener("click", exportPdf);
    byId("run-forecast-btn").addEventListener("click", runForecast);
    byId("run-backtest-btn").addEventListener("click", runBacktest);
    byId("csv-upload-form").addEventListener("submit", uploadCsv);
    const sampleRindBtn = byId("run-sample-rind-btn");
    const cridbRindBtn = byId("run-cridb-rind-btn");
    const rindForm = byId("rind-upload-form");
    if (sampleRindBtn) sampleRindBtn.addEventListener("click", () => runSampleRindInspection("procedural"));
    if (cridbRindBtn) cridbRindBtn.addEventListener("click", () => runSampleRindInspection("cridb"));
    if (rindForm) rindForm.addEventListener("submit", runCustomRindUpload);
    byId("run-watchdog-btn").addEventListener("click", runWatchdogCheck);
    byId("push-reading-form").addEventListener("submit", pushLiveReading);
    byId("test-notify-btn").addEventListener("click", sendTestNotification);
    byId("icl-scan-btn").addEventListener("click", () => runIclImputation(null));
    byId("icl-demo-btn").addEventListener("click", () => runIclImputation(32));
    byId("icl-bootstrap-btn").addEventListener("click", bootstrapIclLabels);
    byId("icl-classify-btn").addEventListener("click", classifyLatestWindow);
    byId("icl-label-form").addEventListener("submit", saveLatestEventLabel);

    byId("clear-sim-btn").addEventListener("click", async function () {
      state.scenario = "none";
      byId("scenario-select").value = "none";
      state.simulatedForecast = false;
      state.simulatedAlerts = [];
      await runForecast();
    });

    byId("cave-select").addEventListener("change", async function (evt) {
      state.currentCaveId = evt.target.value;
      state.forecast = null;
      state.backtestReport = null;
      state.btWindow = "all";
      state.iclReport = null;
      state.iclClassification = null;
      renderIclImputation();
      renderIclClassification();
      state.simulatedForecast = false;
      state.simulatedAlerts = [];
      state.scenario = "none";
      byId("scenario-select").value = "none";
      const nextCave = getCurrentCave();
      state.useWeatherCovariates = hasMatchedWeather(nextCave);
      state.showWeather = hasMatchedWeather(nextCave);
      syncSiteCapabilityControls();
      renderBacktest(null);
      try {
        await loadCaveData();
        await loadLatestForecast();
        autoLoadBacktest();
      } catch (err) {
        showBanner("Failed to switch site: " + err.message, "error");
      }
    });

    byId("metric-toggle").querySelectorAll(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", function () {
        if (btn.disabled) return;
        byId("metric-toggle").querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.metric = btn.getAttribute("data-metric");
        renderForecastChart();
      });
    });

    byId("bt-metric-toggle").querySelectorAll(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", function () {
        if (btn.disabled) return;
        byId("bt-metric-toggle").querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.btMetric = btn.getAttribute("data-metric");
        renderBacktestExplorer();
      });
    });

    byId("bt-show-baseline").addEventListener("change", function (evt) {
      state.btShowBaseline = evt.target.checked;
      renderBacktestExplorer();
    });

    byId("bt-show-28m").addEventListener("change", function (evt) {
      state.btShow28m = evt.target.checked;
      renderBacktestExplorer();
    });

    byId("bt-show-misses").addEventListener("change", function (evt) {
      state.btShowMisses = evt.target.checked;
      renderBacktestExplorer();
    });

    byId("horizon-toggle").querySelectorAll(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", function () {
        byId("horizon-toggle").querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.horizonHours = parseInt(btn.getAttribute("data-horizon"), 10) || 24;
        runForecast();
      });
    });

    const histToggle = byId("history-toggle");
    if (histToggle) {
      histToggle.querySelectorAll(".seg-btn").forEach((btn) => {
        btn.addEventListener("click", function () {
          histToggle.querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active"));
          btn.classList.add("active");
          state.historyHours = parseInt(btn.getAttribute("data-history-hours"), 10) || 0;
          renderForecastChart();
        });
      });
    }

    const langToggle = byId("lang-toggle");
    if (langToggle) {
      langToggle.querySelectorAll(".lang-btn").forEach((btn) => {
        btn.addEventListener("click", function () {
          applyLanguage(btn.getAttribute("data-lang"));
        });
      });
    }

    const dropzone = byId("csv-dropzone");
    const fileInput = byId("csv-file-input");
    const fileNameEl = byId("csv-file-name");
    const openImportBtn = byId("open-import-btn");
    const updateSelectedFileLabel = () => {
      if (!fileNameEl || !fileInput) return;
      if (fileInput.files && fileInput.files.length > 0) {
        fileNameEl.textContent = "Selected: " + fileInput.files[0].name;
      } else {
        fileNameEl.textContent = t("dropzone_sub");
      }
    };
    if (dropzone && fileInput) {
      dropzone.addEventListener("click", () => fileInput.click());
      dropzone.addEventListener("keydown", (evt) => {
        if (evt.key === "Enter" || evt.key === " ") {
          evt.preventDefault();
          fileInput.click();
        }
      });
      ["dragenter", "dragover"].forEach((name) => {
        dropzone.addEventListener(name, (evt) => {
          evt.preventDefault();
          dropzone.classList.add("dragover");
        });
      });
      ["dragleave", "drop"].forEach((name) => {
        dropzone.addEventListener(name, (evt) => {
          evt.preventDefault();
          dropzone.classList.remove("dragover");
        });
      });
      dropzone.addEventListener("drop", (evt) => {
        const files = evt.dataTransfer && evt.dataTransfer.files;
        if (files && files.length > 0) {
          fileInput.files = files;
          updateSelectedFileLabel();
        }
      });
      fileInput.addEventListener("change", updateSelectedFileLabel);
    }
    if (openImportBtn && dropzone) {
      openImportBtn.addEventListener("click", () => {
        dropzone.scrollIntoView({ behavior: "smooth", block: "center" });
        dropzone.focus();
      });
    }

    const labelsDetails = byId("icl-labels-details");
    if (labelsDetails) {
      labelsDetails.addEventListener("toggle", () => {
        labelsDetails.setAttribute("data-user-toggled", "true");
      });
    }

    byId("use-weather-covariates-toggle").addEventListener("change", function (evt) {
      state.useWeatherCovariates = evt.target.checked;
      runForecast();
    });

    byId("overlay-weather-toggle").addEventListener("change", function (evt) {
      state.showWeather = evt.target.checked;
      renderForecastChart();
    });

    byId("scenario-select").addEventListener("change", function (evt) {
      state.scenario = evt.target.value;
      runForecast();
    });

    byId("backend-select").addEventListener("change", function (evt) {
      state.backend = evt.target.value;
      runForecast();
    });

    byId("alert-filter-toggle").querySelectorAll(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", function () {
        byId("alert-filter-toggle").querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.alertFilter = btn.getAttribute("data-filter");
        renderAlerts();
      });
    });
  }

  function applyTheme(theme) {
    const normalized = theme === "dark" ? "dark" : "light";
    document.documentElement.setAttribute("data-theme", normalized);
    try {
      localStorage.setItem("cheesestral_theme", normalized);
    } catch (_) {
      // Ignore storage restriction in private mode
    }
    const labelEl = byId("theme-toggle-label");
    const iconEl = byId("theme-icon");
    if (labelEl) {
      labelEl.textContent = normalized === "dark" ? t("theme_light") : t("theme_dark");
    }
    if (iconEl) {
      iconEl.innerHTML =
        normalized === "dark"
          ? "<circle cx='12' cy='12' r='4'/><path d='M12 2v2'/><path d='M12 20v2'/><path d='m4.93 4.93 1.41 1.41'/><path d='m17.66 17.66 1.41 1.41'/><path d='M2 12h2'/><path d='M20 12h2'/><path d='m6.34 17.66-1.41 1.41'/><path d='m19.07 4.93-1.41 1.41'/>"
          : "<path d='M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z'/>";
    }
    if (state.forecast) {
      renderForecastChart();
    }
    if (state.backtestReport) {
      renderBacktest(state.backtestReport);
    }
    if (state.iclReport) {
      renderIclImputation();
    }
    if (window.CheesestralCharts && window.CheesestralCharts.renderWindowSparkline) {
      window.CheesestralCharts.renderWindowSparkline(byId("icl-window-sparkline"), state.telemetrySeries, {
        cave: getCurrentCave(),
        title: t("spark_title"),
      });
    }
  }

  function initTheme() {
    let saved = "light";
    try {
      const raw = localStorage.getItem("cheesestral_theme");
      if (raw === "dark" || raw === "light") saved = raw;
    } catch (_) {
      saved = "light";
    }
    applyTheme(saved);
  }

  function setActiveView(viewId) {
    state.activeView = viewId;
    document.querySelectorAll(".workspace-view[data-view-panel]").forEach((panel) => {
      panel.hidden = panel.getAttribute("data-view-panel") !== viewId;
    });
    document.querySelectorAll(".sidebar-link[data-view]").forEach((btn) => {
      const isActive = btn.getAttribute("data-view") === viewId;
      btn.classList.toggle("active", isActive);
      btn.setAttribute("aria-selected", isActive ? "true" : "false");
    });
    if (viewId === "backtest" && state.backtestReport) {
      renderBacktestExplorer();
    } else if (viewId === "ops") {
      if (state.iclReport) renderIclImputation();
      if (window.CheesestralCharts && window.CheesestralCharts.renderWindowSparkline) {
        window.CheesestralCharts.renderWindowSparkline(byId("icl-window-sparkline"), state.telemetrySeries, {
          cave: getCurrentCave(),
          title: t("spark_title"),
        });
      }
    }
    window.scrollTo({ top: 0, behavior: "auto" });
  }

  function wireSidebarNav() {
    const btns = Array.from(document.querySelectorAll(".sidebar-link[data-view]"));
    btns.forEach((btn) => {
      btn.addEventListener("click", function () {
        setActiveView(btn.getAttribute("data-view"));
      });
    });
    const advBtn = byId("forecast-adv-toggle");
    const advDrawer = byId("forecast-advanced-drawer");
    if (advBtn && advDrawer) {
      advBtn.addEventListener("click", function () {
        const opening = advDrawer.hidden;
        advDrawer.hidden = !opening;
        advBtn.setAttribute("aria-expanded", opening ? "true" : "false");
      });
    }
    setActiveView(state.activeView || "monitor");
  }

  async function init() {
    initTheme();
    initLanguage();
    wireEvents();
    wireSidebarNav();
    const themeBtn = byId("theme-toggle-btn");
    if (themeBtn) {
      themeBtn.addEventListener("click", function () {
        const cur = document.documentElement.getAttribute("data-theme") === "dark" ? "dark" : "light";
        applyTheme(cur === "dark" ? "light" : "dark");
      });
    }
    try {
      await loadHealthAndCaves();
      if (state.health && typeof state.health.auto_forecast_interval_seconds === "number" && state.health.auto_forecast_interval_seconds > 0) {
        state.autoForecastIntervalSec = state.health.auto_forecast_interval_seconds;
      }
      await loadCaveData();
      await loadLatestForecast();
      startAutoForecastLoop();
      autoLoadBacktest();
    } catch (err) {
      updateStatusBadge();
      showBanner("Initial connection notice: " + err.message, "error");
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
