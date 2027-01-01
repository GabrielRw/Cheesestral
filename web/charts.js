/* Cheesestral custom offline SVG charts */
(function () {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";

  const LIGHT_COLOR_MAP = {
    "#141414": "#18181B",
    "#4D4942": "#52525B",
    "#E6E1D6": "#E6E4DD",
    "#F0ECE3": "#EFECE6",
    "#ECF5EE": "#ECFDF3",
    "#2E6B42": "#15803D",
    "#1F6B3B": "#15803D",
    "#205493": "#2563EB",
    "#1D4ED8": "#2563EB",
    "#93C5FD": "#93C5FD",
    "#6D28D9": "#7C3AED",
    "#C4B5FD": "#C4B5FD",
    "#64748B": "#71717A",
    "#CBD5E1": "#CBD5E1",
    "#FF4200": "#FA500F",
    "#FF7000": "#FA500F",
    "#FFA800": "#FFAF01",
    "#FFD800": "#FFD800",
    "#E10500": "#DC2626",
    "#B30400": "#C4001D",
    "#A84A00": "#B45309",
    "#FFF4E5": "#FFF8E0",
  };

  const DARK_COLOR_MAP = {
    "#141414": "#F4F4F5",
    "#4D4942": "#A1A1AA",
    "#E6E1D6": "#2E2E33",
    "#F0ECE3": "#26262A",
    "#ECF5EE": "#162A1D",
    "#2E6B42": "#4ADE80",
    "#1F6B3B": "#4ADE80",
    "#205493": "#60A5FA",
    "#1D4ED8": "#60A5FA",
    "#93C5FD": "#3B82F6",
    "#6D28D9": "#A78BFA",
    "#C4B5FD": "#7C3AED",
    "#64748B": "#A1A1AA",
    "#CBD5E1": "#52525B",
    "#FF4200": "#FA500F",
    "#FF7000": "#FF8204",
    "#FFA800": "#FFAF01",
    "#FFD800": "#FFD800",
    "#E10500": "#FCA5A5",
    "#B30400": "#FF9E75",
    "#A84A00": "#FBBF24",
    "#FFF4E5": "#2A2212",
  };

  function isDarkTheme() {
    return document.documentElement.getAttribute("data-theme") === "dark";
  }

  function mapThemeColor(val) {
    if (typeof val !== "string" || !val.startsWith("#")) return val;
    const key = val.toUpperCase();
    const map = isDarkTheme() ? DARK_COLOR_MAP : LIGHT_COLOR_MAP;
    return map[key] || val;
  }

  function el(tag, attrs, parent) {
    const node = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      for (const key of Object.keys(attrs)) {
        if (attrs[key] !== undefined && attrs[key] !== null) {
          let val = String(attrs[key]);
          if (key === "fill" || key === "stroke") {
            val = mapThemeColor(val);
          }
          node.setAttribute(key, val);
        }
      }
    }
    if (parent) {
      parent.appendChild(node);
    }
    return node;
  }

  function formatShortTime(isoStr) {
    if (!isoStr) return "";
    const d = new Date(isoStr);
    if (Number.isNaN(d.getTime())) return String(isoStr).slice(5, 16);
    const months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
    const hh = String(d.getUTCHours()).padStart(2, "0");
    const mm = String(d.getUTCMinutes()).padStart(2, "0");
    return months[d.getUTCMonth()] + " " + d.getUTCDate() + " " + hh + ":" + mm;
  }

  function formatTickTime(isoStr, spanMs) {
    if (!isoStr) return "";
    const d = new Date(isoStr);
    if (Number.isNaN(d.getTime())) return String(isoStr).slice(5, 16);
    const months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
    const hh = String(d.getUTCHours()).padStart(2, "0");
    const mm = String(d.getUTCMinutes()).padStart(2, "0");
    if (spanMs >= 24 * 3600 * 1000) {
      return months[d.getUTCMonth()] + " " + d.getUTCDate() + " " + hh + ":" + mm;
    }
    if (hh === "00" && mm === "00") {
      return months[d.getUTCMonth()] + " " + d.getUTCDate();
    }
    return hh + ":" + mm;
  }

  function num(v) {
    return typeof v === "number" && Number.isFinite(v) ? v : null;
  }

  function renderForecastChart(container, tooltipEl, options) {
    const existingSvg = container.querySelector("svg");
    if (existingSvg) existingSvg.remove();

    const emptyEl = container.querySelector(".chart-empty");
    const {
      metric,
      forecast,
      telemetrySeries,
      weatherSeries,
      showWeather,
      cave,
      historyHours,
    } = options;

    const unit = metric === "humidity" ? "% RH" : "°C";
    const metricLabel =
      metric === "humidity"
        ? "Relative Humidity"
        : metric === "dew_point"
        ? "Dew Point"
        : "Temperature";

    let histTimes = [];
    let histVals = [];
    let fcTimes = [];
    let p10 = [];
    let p50 = [];
    let p90 = [];

    if (forecast && Array.isArray(forecast.history_timestamps) && forecast.history_timestamps.length > 0) {
      histTimes = forecast.history_timestamps.slice();
      if (metric === "humidity") {
        histVals = forecast.history_rh_pct || [];
      } else if (metric === "dew_point") {
        histVals = forecast.history_dew_point_c || [];
      } else {
        histVals = forecast.history_temp_c || [];
      }

      const qs =
        metric === "humidity"
          ? forecast.rh_forecast
          : metric === "dew_point"
          ? forecast.dew_point_forecast
          : forecast.temp_forecast;
      if (qs && Array.isArray(qs.timestamps)) {
        fcTimes = qs.timestamps.slice();
        p10 = qs.p10 || [];
        p50 = qs.p50 || [];
        p90 = qs.p90 || [];
      }
    } else if (Array.isArray(telemetrySeries) && telemetrySeries.length > 0) {
      histTimes = telemetrySeries.map((pt) => pt.timestamp);
      histVals = telemetrySeries.map((pt) =>
        metric === "humidity"
          ? num(pt.humidity_rh)
          : metric === "dew_point"
          ? num(pt.dew_point_c)
          : num(pt.temperature_c)
      );
    }

    if (histTimes.length === 0 && fcTimes.length === 0) {
      if (emptyEl) {
        emptyEl.hidden = false;
        emptyEl.textContent = "No telemetry available yet for this cave.";
      }
      return;
    }
    if (emptyEl) emptyEl.hidden = true;

    const histKeepHours = typeof historyHours === "number" && historyHours > 0 ? historyHours : 0;
    if (histKeepHours > 0 && histTimes.length > 0) {
      let lastHistMs = null;
      for (let i = histTimes.length - 1; i >= 0; i--) {
        const parsed = Date.parse(histTimes[i]);
        if (!Number.isNaN(parsed)) {
          lastHistMs = parsed;
          break;
        }
      }
      if (lastHistMs !== null) {
        const cutoffMs = lastHistMs - histKeepHours * 3600 * 1000;
        const nextTimes = [];
        const nextVals = [];
        for (let i = 0; i < histTimes.length; i++) {
          const parsed = Date.parse(histTimes[i]);
          if (!Number.isNaN(parsed) && parsed >= cutoffMs) {
            nextTimes.push(histTimes[i]);
            nextVals.push(histVals[i]);
          }
        }
        if (nextTimes.length >= 16) {
          histTimes = nextTimes;
          histVals = nextVals;
        } else if (histTimes.length > 16) {
          const startIdx = histTimes.length - 16;
          histTimes = histTimes.slice(startIdx);
          histVals = histVals.slice(startIdx);
        }
      }
    }

    const allPoints = [];
    for (let i = 0; i < histTimes.length; i++) {
      const tMs = Date.parse(histTimes[i]);
      const val = num(histVals[i]);
      if (!Number.isNaN(tMs)) {
        allPoints.push({
          kind: "history",
          iso: histTimes[i],
          tMs,
          value: val,
        });
      }
    }

    const forecastStartMs =
      fcTimes.length > 0 && !Number.isNaN(Date.parse(fcTimes[0]))
        ? Date.parse(fcTimes[0])
        : null;

    for (let i = 0; i < fcTimes.length; i++) {
      const tMs = Date.parse(fcTimes[i]);
      if (!Number.isNaN(tMs)) {
        allPoints.push({
          kind: "forecast",
          iso: fcTimes[i],
          tMs,
          p10: num(p10[i]),
          p50: num(p50[i]),
          p90: num(p90[i]),
        });
      }
    }

    if (allPoints.length === 0) {
      if (emptyEl) {
        emptyEl.hidden = false;
        emptyEl.textContent = "Insufficient timestamped points to render chart.";
      }
      return;
    }

    const minT = Math.min(...allPoints.map((p) => p.tMs));
    const maxT = Math.max(...allPoints.map((p) => p.tMs));
    const spanT = Math.max(maxT - minT, 1);

    const weatherPts = [];
    if (showWeather && Array.isArray(weatherSeries)) {
      for (const w of weatherSeries) {
        const tMs = Date.parse(w.timestamp);
        if (Number.isNaN(tMs) || tMs < minT || tMs > maxT) continue;
        const wVal =
          metric === "humidity"
            ? num(w.relative_humidity_2m)
            : num(w.temperature_2m);
        if (wVal !== null) {
          weatherPts.push({ iso: w.timestamp, tMs, value: wVal });
        }
      }
    }

    const yVals = [];
    for (const p of allPoints) {
      if (p.kind === "history" && p.value !== null) yVals.push(p.value);
      if (p.kind === "forecast") {
        if (p.p10 !== null) yVals.push(p.p10);
        if (p.p50 !== null) yVals.push(p.p50);
        if (p.p90 !== null) yVals.push(p.p90);
      }
    }

    let targetLow = null;
    let targetHigh = null;
    if (cave && metric === "temperature") {
      targetLow = cave.target_temp_c - cave.temp_tolerance_c;
      targetHigh = cave.target_temp_c + cave.temp_tolerance_c;
      yVals.push(targetLow, targetHigh);
    } else if (cave && metric === "humidity") {
      targetLow = cave.target_rh_pct - cave.rh_tolerance_pct;
      targetHigh = cave.target_rh_pct + cave.rh_tolerance_pct;
      yVals.push(targetLow, targetHigh);
    }

    if (yVals.length === 0) yVals.push(0, 1);
    let yMin = Math.min(...yVals);
    let yMax = Math.max(...yVals);
    const yPad = Math.max((yMax - yMin) * 0.14, metric === "humidity" ? 2.5 : 0.8);
    yMin -= yPad;
    yMax += yPad;
    const ySpan = Math.max(yMax - yMin, 1e-6);

    let wMin = 0;
    let wMax = 1;
    let wSpan = 1;
    if (weatherPts.length > 0) {
      const wVals = weatherPts.map((p) => p.value);
      wMin = Math.min(...wVals);
      wMax = Math.max(...wVals);
      const wPad = Math.max((wMax - wMin) * 0.18, 2);
      wMin -= wPad;
      wMax += wPad;
      wSpan = Math.max(wMax - wMin, 1e-6);
    }

    const width = 1120;
    const height = 350;
    const margin = {
      top: 24,
      right: weatherPts.length > 0 ? 64 : 26,
      bottom: 42,
      left: 60,
    };
    const plotW = width - margin.left - margin.right;
    const plotH = height - margin.top - margin.bottom;

    const xOf = (tMs) => margin.left + ((tMs - minT) / spanT) * plotW;
    const yOf = (val) => margin.top + plotH - ((val - yMin) / ySpan) * plotH;
    const wyOf = (val) => margin.top + plotH - ((val - wMin) / wSpan) * plotH;

    const svg = el("svg", {
      viewBox: "0 0 " + width + " " + height,
      role: "img",
      "aria-label": metricLabel + " probabilistic forecast chart",
    });

    const gridGroup = el("g", { class: "chart-grid" }, svg);

    // Target tolerance band
    if (targetLow !== null && targetHigh !== null) {
      const bandTop = Math.max(margin.top, yOf(targetHigh));
      const bandBot = Math.min(margin.top + plotH, yOf(targetLow));
      if (bandBot > bandTop) {
        el("rect", {
          x: margin.left,
          y: bandTop,
          width: plotW,
          height: bandBot - bandTop,
          fill: "#ECF5EE",
          opacity: "0.75",
        }, gridGroup);
        el("line", {
          x1: margin.left,
          x2: margin.left + plotW,
          y1: yOf(targetHigh),
          y2: yOf(targetHigh),
          stroke: "#2E6B42",
          "stroke-width": 1,
          "stroke-dasharray": "4,4",
        }, gridGroup);
        el("line", {
          x1: margin.left,
          x2: margin.left + plotW,
          y1: yOf(targetLow),
          y2: yOf(targetLow),
          stroke: "#2E6B42",
          "stroke-width": 1,
          "stroke-dasharray": "4,4",
        }, gridGroup);
      }
    }

    // Horizontal grid lines and Y axis labels
    const yTicks = 5;
    for (let i = 0; i <= yTicks; i++) {
      const v = yMin + (i / yTicks) * ySpan;
      const y = yOf(v);
      el("line", {
        x1: margin.left,
        x2: margin.left + plotW,
        y1: y,
        y2: y,
        stroke: "#E6E1D6",
        "stroke-width": 1,
      }, gridGroup);

      const label = el("text", {
        x: margin.left - 9,
        y: y + 4,
        "text-anchor": "end",
        fill: "#4D4942",
        "font-family": "ui-monospace, SF Mono, Menlo, monospace",
        "font-size": "11",
      }, gridGroup);
      label.textContent = v.toFixed(metric === "humidity" ? 0 : 1);
    }

    // Left Y unit label
    const leftTitle = el("text", {
      x: margin.left,
      y: 13,
      fill: "#141414",
      "font-family": "ui-monospace, SF Mono, Menlo, monospace",
      "font-size": "11",
      "font-weight": "700",
    }, gridGroup);
    leftTitle.textContent = metricLabel + " (" + unit + ")";

    // Right Y axis for Open Meteo covariate overlay
    if (weatherPts.length > 0) {
      for (let i = 0; i <= yTicks; i++) {
        const v = wMin + (i / yTicks) * wSpan;
        const y = wyOf(v);
        const rLabel = el("text", {
          x: margin.left + plotW + 8,
          y: y + 4,
          "text-anchor": "start",
          fill: "#205493",
          "font-family": "ui-monospace, SF Mono, Menlo, monospace",
          "font-size": "11",
        }, gridGroup);
        rLabel.textContent = v.toFixed(metric === "humidity" ? 0 : 1);
      }
      const rightTitle = el("text", {
        x: margin.left + plotW,
        y: 13,
        "text-anchor": "end",
        fill: "#205493",
        "font-family": "ui-monospace, SF Mono, Menlo, monospace",
        "font-size": "11",
        "font-weight": "700",
      }, gridGroup);
      rightTitle.textContent = metric === "humidity" ? "Outdoor RH (%)" : "Outdoor Temp (°C)";
    }

    // X axis ticks across full history plus forecast span
    const xTicks = 6;
    const hourMs = 3600 * 1000;
    const multiDay = spanT >= 24 * hourMs;
    for (let i = 0; i <= xTicks; i++) {
      let t = minT + (i / xTicks) * spanT;
      if (multiDay && i > 0 && i < xTicks) {
        t = Math.round(t / hourMs) * hourMs;
      }
      const x = xOf(t);
      el("line", {
        x1: x,
        x2: x,
        y1: margin.top,
        y2: margin.top + plotH,
        stroke: "#F0ECE3",
        "stroke-width": 1,
      }, gridGroup);

      const tLabel = el("text", {
        x: x,
        y: margin.top + plotH + 22,
        "text-anchor": i === 0 ? "start" : i === xTicks ? "end" : "middle",
        fill: "#4D4942",
        "font-family": "ui-monospace, SF Mono, Menlo, monospace",
        "font-size": "11",
      }, gridGroup);
      tLabel.textContent = formatTickTime(new Date(t).toISOString(), spanT);
    }

    // Axis border frame
    el("rect", {
      x: margin.left,
      y: margin.top,
      width: plotW,
      height: plotH,
      fill: "none",
      stroke: "#141414",
      "stroke-width": 1,
    }, gridGroup);

    const dataGroup = el("g", { class: "chart-series" }, svg);

    // P10 to P90 uncertainty fan polygon
    const fcPts = allPoints.filter((p) => p.kind === "forecast" && p.p10 !== null && p.p90 !== null);
    const histValid = allPoints.filter((p) => p.kind === "history" && p.value !== null);
    if (fcPts.length > 0) {
      const upper = [];
      const lower = [];
      if (histValid.length > 0) {
        const lastH = histValid[histValid.length - 1];
        upper.push(xOf(lastH.tMs).toFixed(1) + "," + yOf(lastH.value).toFixed(1));
        lower.unshift(xOf(lastH.tMs).toFixed(1) + "," + yOf(lastH.value).toFixed(1));
      }
      for (const p of fcPts) {
        upper.push(xOf(p.tMs).toFixed(1) + "," + yOf(p.p90).toFixed(1));
        lower.unshift(xOf(p.tMs).toFixed(1) + "," + yOf(p.p10).toFixed(1));
      }
      el("polygon", {
        points: upper.concat(lower).join(" "),
        fill: "#FFA800",
        "fill-opacity": "0.28",
        stroke: "#FF7000",
        "stroke-width": 1,
      }, dataGroup);
    }

    // Weather covariate dashed line
    if (weatherPts.length > 1) {
      const wPath = weatherPts
        .map((p, idx) => (idx === 0 ? "M" : "L") + xOf(p.tMs).toFixed(1) + "," + wyOf(p.value).toFixed(1))
        .join(" ");
      el("path", {
        d: wPath,
        fill: "none",
        stroke: "#205493",
        "stroke-width": 1.6,
        "stroke-dasharray": "5,4",
        opacity: "0.85",
      }, dataGroup);
    }

    // Historical line
    if (histValid.length > 1) {
      const hPath = histValid
        .map((p, idx) => (idx === 0 ? "M" : "L") + xOf(p.tMs).toFixed(1) + "," + yOf(p.value).toFixed(1))
        .join(" ");
      el("path", {
        d: hPath,
        fill: "none",
        stroke: "#141414",
        "stroke-width": 2,
      }, dataGroup);
    }

    // Forecast P50 line
    const fcMid = allPoints.filter((p) => p.kind === "forecast" && p.p50 !== null);
    if (fcMid.length > 0) {
      const pts = [];
      if (histValid.length > 0) {
        const lastH = histValid[histValid.length - 1];
        pts.push("M" + xOf(lastH.tMs).toFixed(1) + "," + yOf(lastH.value).toFixed(1));
      }
      for (let i = 0; i < fcMid.length; i++) {
        const cmd = pts.length === 0 ? "M" : "L";
        pts.push(cmd + xOf(fcMid[i].tMs).toFixed(1) + "," + yOf(fcMid[i].p50).toFixed(1));
      }
      el("path", {
        d: pts.join(" "),
        fill: "none",
        stroke: "#E10500",
        "stroke-width": 2.4,
      }, dataGroup);
    }

    // Forecast start divider line
    if (forecastStartMs !== null) {
      const fx = xOf(forecastStartMs);
      el("line", {
        x1: fx,
        x2: fx,
        y1: margin.top,
        y2: margin.top + plotH,
        stroke: "#FF4200",
        "stroke-width": 1.4,
        "stroke-dasharray": "4,3",
      }, dataGroup);
      const tag = el("text", {
        x: Math.min(fx + 5, margin.left + plotW - 92),
        y: margin.top + 13,
        fill: "#B30400",
        "font-family": "ui-monospace, SF Mono, Menlo, monospace",
        "font-size": "10",
        "font-weight": "700",
      }, dataGroup);
      tag.textContent = "FORECAST START";
    }

    // Hover crosshair and hit overlay
    const hoverLine = el("line", {
      x1: 0,
      x2: 0,
      y1: margin.top,
      y2: margin.top + plotH,
      stroke: "#141414",
      "stroke-width": 1,
      "stroke-dasharray": "2,2",
      visibility: "hidden",
    }, svg);

    const hoverDot = el("rect", {
      x: 0,
      y: 0,
      width: 6,
      height: 6,
      fill: "#E10500",
      stroke: "#141414",
      "stroke-width": 1,
      visibility: "hidden",
    }, svg);

    const overlay = el("rect", {
      x: margin.left,
      y: margin.top,
      width: plotW,
      height: plotH,
      fill: "transparent",
      cursor: "crosshair",
    }, svg);

    function findNearestWeather(tMs) {
      if (weatherPts.length === 0) return null;
      let best = null;
      let bestDiff = Infinity;
      for (const w of weatherPts) {
        const diff = Math.abs(w.tMs - tMs);
        if (diff < bestDiff) {
          bestDiff = diff;
          best = w;
        }
      }
      return bestDiff <= 3 * 3600 * 1000 ? best : null;
    }

    overlay.addEventListener("mousemove", function (evt) {
      const rect = svg.getBoundingClientRect();
      const svgX = ((evt.clientX - rect.left) / rect.width) * width;
      const targetMs = minT + ((svgX - margin.left) / plotW) * spanT;

      let nearest = null;
      let bestDiff = Infinity;
      for (const pt of allPoints) {
        const diff = Math.abs(pt.tMs - targetMs);
        if (diff < bestDiff) {
          bestDiff = diff;
          nearest = pt;
        }
      }
      if (!nearest) return;

      const px = xOf(nearest.tMs);
      const valForDot = nearest.kind === "history" ? nearest.value : nearest.p50;
      hoverLine.setAttribute("x1", String(px));
      hoverLine.setAttribute("x2", String(px));
      hoverLine.setAttribute("visibility", "visible");

      if (valForDot !== null) {
        hoverDot.setAttribute("x", String(px - 3));
        hoverDot.setAttribute("y", String(yOf(valForDot) - 3));
        hoverDot.setAttribute("fill", nearest.kind === "history" ? "#141414" : "#E10500");
        hoverDot.setAttribute("visibility", "visible");
      } else {
        hoverDot.setAttribute("visibility", "hidden");
      }

      if (tooltipEl) {
        const lines = ["<div><strong>" + formatShortTime(nearest.iso) + " UTC</strong></div>"];
        if (nearest.kind === "history") {
          lines.push("<div>Measured: " + (nearest.value !== null ? nearest.value.toFixed(2) + " " + unit : "N/A") + "</div>");
        } else {
          lines.push("<div>P50 Median: " + (nearest.p50 !== null ? nearest.p50.toFixed(2) + " " + unit : "N/A") + "</div>");
          lines.push("<div>P10 to P90: " + (nearest.p10 !== null ? nearest.p10.toFixed(2) : "N/A") + " to " + (nearest.p90 !== null ? nearest.p90.toFixed(2) : "N/A") + " " + unit + "</div>");
        }
        const nw = findNearestWeather(nearest.tMs);
        if (nw) {
          const wUnit = metric === "humidity" ? "% RH" : "°C";
          lines.push("<div style='color:#FFD800'>Outdoor: " + nw.value.toFixed(1) + " " + wUnit + "</div>");
        }
        tooltipEl.innerHTML = lines.join("");
        tooltipEl.hidden = false;

        const containerRect = container.getBoundingClientRect();
        const relX = evt.clientX - containerRect.left;
        const relY = evt.clientY - containerRect.top;
        const tipW = 195;
        const leftPos = relX + 14 + tipW > containerRect.width ? Math.max(8, relX - tipW - 14) : relX + 14;
        const topPos = Math.max(8, Math.min(relY - 12, containerRect.height - 96));
        tooltipEl.style.left = leftPos + "px";
        tooltipEl.style.top = topPos + "px";
      }
    });

    overlay.addEventListener("mouseleave", function () {
      hoverLine.setAttribute("visibility", "hidden");
      hoverDot.setAttribute("visibility", "hidden");
      if (tooltipEl) tooltipEl.hidden = true;
    });

    container.appendChild(svg);
  }

  function renderBacktestBarChart(container, report, hasHumidityFlag) {
    container.innerHTML = "";
    const width = 960;
    const height = 160;
    const margin = { top: 26, right: 20, bottom: 24, left: 20 };
    const plotW = width - margin.left - margin.right;
    const showHum = hasHumidityFlag !== false;

    let baseDpMae = null;
    if (showHum && Array.isArray(report.ablations)) {
      const baseRow = report.ablations.find((a) =>
        String(a.name || a.model_id || "").toLowerCase().includes("baseline")
      );
      if (baseRow && typeof baseRow.dp_mae_c === "number") {
        baseDpMae = baseRow.dp_mae_c;
      }
    }

    const groups = [
      {
        label: "Temp MAE (°C)",
        model: Number(report.temp_mae_c) || 0,
        baseline: Number(report.baseline_temp_mae_c) || 0,
      },
    ];

    if (showHum) {
      groups.push({
        label: "RH MAE (%)",
        model: Number(report.rh_mae_pct) || 0,
        baseline: Number(report.baseline_rh_mae_pct) || 0,
      });
      if (typeof report.dp_mae_c === "number" && Number.isFinite(report.dp_mae_c)) {
        groups.push({
          label: "Dew Point MAE (°C)",
          model: report.dp_mae_c,
          baseline: baseDpMae,
        });
      }
    }

    const svg = el("svg", {
      viewBox: "0 0 " + width + " " + height,
      role: "img",
      "aria-label": "Backtest error comparison bar chart",
    });

    const title = el("text", {
      x: margin.left,
      y: 16,
      fill: "#141414",
      "font-family": "ui-monospace, SF Mono, Menlo, monospace",
      "font-size": "11",
      "font-weight": "700",
    }, svg);
    title.textContent = "ERROR COMPARISON (LOWER IS BETTER): TIMESTRAL ORANGE VERSUS BASELINE CHARCOAL";

    const slotW = groups.length === 1 ? Math.min(plotW * 0.58, 520) : plotW / groups.length;
    const startOffset = groups.length === 1 ? (plotW - slotW) / 2 : 0;
    groups.forEach((g, idx) => {
      const gx = margin.left + startOffset + idx * slotW;
      const innerW = slotW - 24;
      const hasBase = typeof g.baseline === "number" && Number.isFinite(g.baseline);
      const maxVal = Math.max(g.model, hasBase ? g.baseline : 0, 0.1) * 1.25;
      const barH = 22;

      const label = el("text", {
        x: gx,
        y: margin.top + 14,
        fill: "#4D4942",
        "font-family": "ui-monospace, SF Mono, Menlo, monospace",
        "font-size": "11",
        "font-weight": "700",
      }, svg);
      label.textContent = g.label;

      const mW = Math.max(4, (g.model / maxVal) * (innerW - 108));
      el("rect", {
        x: gx,
        y: margin.top + 24,
        width: mW,
        height: barH,
        fill: "#FF7000",
        stroke: "#141414",
        "stroke-width": 1,
      }, svg);
      const mTxt = el("text", {
        x: gx + mW + 8,
        y: margin.top + 39,
        fill: "#141414",
        "font-family": "ui-monospace, SF Mono, Menlo, monospace",
        "font-size": "11",
        "font-weight": "700",
      }, svg);
      mTxt.textContent = "Timestral " + g.model.toFixed(3);

      if (hasBase) {
        const bW = Math.max(4, (g.baseline / maxVal) * (innerW - 108));
        el("rect", {
          x: gx,
          y: margin.top + 56,
          width: bW,
          height: barH,
          fill: "#141414",
          stroke: "#141414",
          "stroke-width": 1,
        }, svg);
        const bTxt = el("text", {
          x: gx + bW + 8,
          y: margin.top + 71,
          fill: "#4D4942",
          "font-family": "ui-monospace, SF Mono, Menlo, monospace",
          "font-size": "11",
        }, svg);
        bTxt.textContent = "Baseline " + g.baseline.toFixed(3);
      }
    });

    container.appendChild(svg);
  }

  function getTraceMetricSeries(trace, metric) {
    if (metric === "humidity") {
      return {
        label: "Relative Humidity",
        unit: "% RH",
        ctx: trace.context_rh_pct || [],
        actual: trace.actual_rh_pct || [],
        p10: trace.timestral_rh_p10 || [],
        p50: trace.timestral_rh_p50 || [],
        p90: trace.timestral_rh_p90 || [],
        baseline: trace.baseline_rh_p50 || [],
        m28: trace.ablation_28m_rh_p50 || [],
        mae: num(trace.rh_mae_pct),
        baseMae: num(trace.baseline_rh_mae_pct),
        cov: num(trace.rh_coverage_80_pct),
        pinball: num(trace.rh_pinball_loss),
        misses: typeof trace.rh_out_of_band_count === "number" ? trace.rh_out_of_band_count : null,
        digits: 1,
      };
    }
    if (metric === "dew_point") {
      return {
        label: "Dew Point",
        unit: "°C",
        ctx: trace.context_dew_point_c || [],
        actual: trace.actual_dew_point_c || [],
        p10: trace.timestral_dp_p10 || [],
        p50: trace.timestral_dp_p50 || [],
        p90: trace.timestral_dp_p90 || [],
        baseline: trace.baseline_dp_p50 || [],
        m28: trace.ablation_28m_dp_p50 || [],
        mae: num(trace.dp_mae_c),
        baseMae: num(trace.baseline_dp_mae_c),
        cov: num(trace.dp_coverage_80_pct),
        pinball: num(trace.dp_pinball_loss),
        misses: typeof trace.dp_out_of_band_count === "number" ? trace.dp_out_of_band_count : null,
        digits: 2,
      };
    }
    return {
      label: "Temperature",
      unit: "°C",
      ctx: trace.context_temp_c || [],
      actual: trace.actual_temp_c || [],
      p10: trace.timestral_temp_p10 || [],
      p50: trace.timestral_temp_p50 || [],
      p90: trace.timestral_temp_p90 || [],
      baseline: trace.baseline_temp_p50 || [],
      m28: trace.ablation_28m_temp_p50 || [],
      mae: num(trace.temp_mae_c),
      baseMae: num(trace.baseline_temp_mae_c),
      cov: num(trace.temp_coverage_80_pct),
      pinball: num(trace.temp_pinball_loss),
      misses: typeof trace.temp_out_of_band_count === "number" ? trace.temp_out_of_band_count : null,
      digits: 2,
    };
  }

  function drawDiamond(parent, cx, cy, r, fill, stroke) {
    const pts = [
      cx.toFixed(1) + "," + (cy - r).toFixed(1),
      (cx + r).toFixed(1) + "," + cy.toFixed(1),
      cx.toFixed(1) + "," + (cy + r).toFixed(1),
      (cx - r).toFixed(1) + "," + cy.toFixed(1),
    ].join(" ");
    return el("polygon", {
      points: pts,
      fill,
      stroke,
      "stroke-width": 1,
    }, parent);
  }

  function renderSingleWindowCharts(mainContainer, subContainer, tooltipEl, trace, opts) {
    const { metric, showBaseline, show28m, showMisses } = opts;
    const s = getTraceMetricSeries(trace, metric);
    const ctxTs = trace.context_timestamps || [];
    const hzTs = trace.horizon_timestamps || [];

    const ctxPts = [];
    for (let i = 0; i < ctxTs.length; i++) {
      const tMs = Date.parse(ctxTs[i]);
      const val = num(s.ctx[i]);
      if (!Number.isNaN(tMs) && val !== null) {
        ctxPts.push({ iso: ctxTs[i], tMs, value: val });
      }
    }

    const hzPts = [];
    for (let i = 0; i < hzTs.length; i++) {
      const tMs = Date.parse(hzTs[i]);
      if (Number.isNaN(tMs)) continue;
      const actual = num(s.actual[i]);
      const p10 = num(s.p10[i]);
      const p50 = num(s.p50[i]);
      const p90 = num(s.p90[i]);
      const base = num(s.baseline[i]);
      const m28 = num(s.m28[i]);
      const miss = actual !== null && p10 !== null && p90 !== null && (actual < p10 || actual > p90);
      const err = actual !== null && p50 !== null ? actual - p50 : null;
      hzPts.push({ iso: hzTs[i], tMs, actual, p10, p50, p90, base, m28, miss, err });
    }

    if (hzPts.length === 0) {
      const emptyEl = mainContainer.querySelector(".chart-empty");
      if (emptyEl) {
        emptyEl.hidden = false;
        emptyEl.textContent = "No trace data available for this metric in window W" + trace.window_index + ".";
      }
      subContainer.hidden = true;
      return;
    }

    const allT = ctxPts.map((p) => p.tMs).concat(hzPts.map((p) => p.tMs));
    const minT = Math.min(...allT);
    const maxT = Math.max(...allT);
    const spanT = Math.max(maxT - minT, 1);

    const yVals = [];
    ctxPts.forEach((p) => yVals.push(p.value));
    hzPts.forEach((p) => {
      if (p.actual !== null) yVals.push(p.actual);
      if (p.p10 !== null) yVals.push(p.p10);
      if (p.p50 !== null) yVals.push(p.p50);
      if (p.p90 !== null) yVals.push(p.p90);
      if (showBaseline && p.base !== null) yVals.push(p.base);
      if (show28m && p.m28 !== null) yVals.push(p.m28);
    });
    if (yVals.length === 0) yVals.push(0, 1);
    let yMin = Math.min(...yVals);
    let yMax = Math.max(...yVals);
    const pad = Math.max((yMax - yMin) * 0.14, metric === "humidity" ? 2.0 : 0.6);
    yMin -= pad;
    yMax += pad;
    const ySpan = Math.max(yMax - yMin, 1e-6);

    const width = 1120;
    const height = 330;
    const margin = { top: 26, right: 26, bottom: 38, left: 60 };
    const plotW = width - margin.left - margin.right;
    const plotH = height - margin.top - margin.bottom;
    const xOf = (tMs) => margin.left + ((tMs - minT) / spanT) * plotW;
    const yOf = (val) => margin.top + plotH - ((val - yMin) / ySpan) * plotH;

    const svg = el("svg", {
      viewBox: "0 0 " + width + " " + height,
      role: "img",
      "aria-label": "Backtest window W" + trace.window_index + " " + s.label + " chart",
    });

    const grid = el("g", null, svg);
    for (let i = 0; i <= 5; i++) {
      const v = yMin + (i / 5) * ySpan;
      const y = yOf(v);
      el("line", { x1: margin.left, x2: margin.left + plotW, y1: y, y2: y, stroke: "#E6E1D6", "stroke-width": 1 }, grid);
      const t = el("text", { x: margin.left - 8, y: y + 4, "text-anchor": "end", fill: "#4D4942", "font-family": "ui-monospace, SF Mono, Menlo, monospace", "font-size": "11" }, grid);
      t.textContent = v.toFixed(metric === "humidity" ? 0 : 1);
    }

    const hourMs = 3600 * 1000;
    const multiDay = spanT >= 24 * hourMs;
    for (let i = 0; i <= 6; i++) {
      let tk = minT + (i / 6) * spanT;
      if (multiDay && i > 0 && i < 6) tk = Math.round(tk / hourMs) * hourMs;
      const x = xOf(tk);
      el("line", { x1: x, x2: x, y1: margin.top, y2: margin.top + plotH, stroke: "#F0ECE3", "stroke-width": 1 }, grid);
      const lbl = el("text", {
        x,
        y: margin.top + plotH + 22,
        "text-anchor": i === 0 ? "start" : i === 6 ? "end" : "middle",
        fill: "#4D4942",
        "font-family": "ui-monospace, SF Mono, Menlo, monospace",
        "font-size": "11",
      }, grid);
      lbl.textContent = formatTickTime(new Date(tk).toISOString(), spanT);
    }

    const title = el("text", { x: margin.left, y: 15, fill: "#141414", "font-family": "ui-monospace, SF Mono, Menlo, monospace", "font-size": "11", "font-weight": "700" }, grid);
    title.textContent = "WINDOW W" + trace.window_index + " | " + s.label.toUpperCase() + " (" + s.unit + ") ACTUAL VERSUS FORECAST";

    el("rect", { x: margin.left, y: margin.top, width: plotW, height: plotH, fill: "none", stroke: "#141414", "stroke-width": 1 }, grid);

    // P10 to P90 uncertainty fan
    const fanPts = hzPts.filter((p) => p.p10 !== null && p.p90 !== null);
    if (fanPts.length > 0) {
      const upper = [];
      const lower = [];
      if (ctxPts.length > 0) {
        const lastC = ctxPts[ctxPts.length - 1];
        upper.push(xOf(lastC.tMs).toFixed(1) + "," + yOf(lastC.value).toFixed(1));
        lower.unshift(xOf(lastC.tMs).toFixed(1) + "," + yOf(lastC.value).toFixed(1));
      }
      fanPts.forEach((p) => {
        upper.push(xOf(p.tMs).toFixed(1) + "," + yOf(p.p90).toFixed(1));
        lower.unshift(xOf(p.tMs).toFixed(1) + "," + yOf(p.p10).toFixed(1));
      });
      el("polygon", {
        points: upper.concat(lower).join(" "),
        fill: "#FFA800",
        "fill-opacity": "0.28",
        stroke: "#FF7000",
        "stroke-width": 1,
      }, svg);
    }

    // Context history line
    if (ctxPts.length > 1) {
      const d = ctxPts.map((p, i) => (i === 0 ? "M" : "L") + xOf(p.tMs).toFixed(1) + "," + yOf(p.value).toFixed(1)).join(" ");
      el("path", { d, fill: "none", stroke: "#141414", "stroke-width": 1.8 }, svg);
    }

    // Backtest origin vertical divider
    const originMs = Date.parse(trace.origin_timestamp || hzPts[0].iso);
    if (!Number.isNaN(originMs)) {
      const ox = xOf(originMs);
      el("line", { x1: ox, x2: ox, y1: margin.top, y2: margin.top + plotH, stroke: "#FF4200", "stroke-width": 1.4, "stroke-dasharray": "4,3" }, svg);
      const tag = el("text", { x: Math.min(ox + 5, margin.left + plotW - 102), y: margin.top + 13, fill: "#B30400", "font-family": "ui-monospace, SF Mono, Menlo, monospace", "font-size": "10", "font-weight": "700" }, svg);
      tag.textContent = "BACKTEST ORIGIN";
    }

    // Statistical baseline P50
    if (showBaseline) {
      const bPts = hzPts.filter((p) => p.base !== null);
      if (bPts.length > 1) {
        const d = bPts.map((p, i) => (i === 0 ? "M" : "L") + xOf(p.tMs).toFixed(1) + "," + yOf(p.base).toFixed(1)).join(" ");
        el("path", { d, fill: "none", stroke: "#64748B", "stroke-width": 1.6, "stroke-dasharray": "5,4" }, svg);
      }
    }

    // Timestral 28M P50
    if (show28m) {
      const mPts = hzPts.filter((p) => p.m28 !== null);
      if (mPts.length > 1) {
        const d = mPts.map((p, i) => (i === 0 ? "M" : "L") + xOf(p.tMs).toFixed(1) + "," + yOf(p.m28).toFixed(1)).join(" ");
        el("path", { d, fill: "none", stroke: "#6D28D9", "stroke-width": 1.8, "stroke-dasharray": "6,3" }, svg);
      }
    }

    // Timestral P50 line
    const p50Pts = hzPts.filter((p) => p.p50 !== null);
    if (p50Pts.length > 0) {
      const segs = [];
      if (ctxPts.length > 0) {
        const lastC = ctxPts[ctxPts.length - 1];
        segs.push("M" + xOf(lastC.tMs).toFixed(1) + "," + yOf(lastC.value).toFixed(1));
      }
      p50Pts.forEach((p) => {
        segs.push((segs.length === 0 ? "M" : "L") + xOf(p.tMs).toFixed(1) + "," + yOf(p.p50).toFixed(1));
      });
      el("path", { d: segs.join(" "), fill: "none", stroke: "#FF4200", "stroke-width": 2.2 }, svg);
    }

    // Ground truth actual line
    const actPts = hzPts.filter((p) => p.actual !== null);
    if (actPts.length > 0) {
      const segs = [];
      if (ctxPts.length > 0) {
        const lastC = ctxPts[ctxPts.length - 1];
        segs.push("M" + xOf(lastC.tMs).toFixed(1) + "," + yOf(lastC.value).toFixed(1));
      }
      actPts.forEach((p) => {
        segs.push((segs.length === 0 ? "M" : "L") + xOf(p.tMs).toFixed(1) + "," + yOf(p.actual).toFixed(1));
      });
      el("path", { d: segs.join(" "), fill: "none", stroke: "#1D4ED8", "stroke-width": 2.2 }, svg);
    }

    // Out of band miss diamonds
    if (showMisses) {
      hzPts.forEach((p) => {
        if (p.miss && p.actual !== null) {
          drawDiamond(svg, xOf(p.tMs), yOf(p.actual), 4.5, "#E10500", "#141414");
        }
      });
    }

    // Interactive hover overlay
    const hoverLine = el("line", { x1: 0, x2: 0, y1: margin.top, y2: margin.top + plotH, stroke: "#141414", "stroke-width": 1, "stroke-dasharray": "2,2", visibility: "hidden" }, svg);
    const overlay = el("rect", { x: margin.left, y: margin.top, width: plotW, height: plotH, fill: "transparent", cursor: "crosshair" }, svg);

    overlay.addEventListener("mousemove", function (evt) {
      const rect = svg.getBoundingClientRect();
      const svgX = ((evt.clientX - rect.left) / rect.width) * width;
      const targetMs = minT + ((svgX - margin.left) / plotW) * spanT;

      let best = null;
      let bestDiff = Infinity;
      hzPts.forEach((p) => {
        const diff = Math.abs(p.tMs - targetMs);
        if (diff < bestDiff) {
          bestDiff = diff;
          best = p;
        }
      });
      if (!best) return;

      const px = xOf(best.tMs);
      hoverLine.setAttribute("x1", String(px));
      hoverLine.setAttribute("x2", String(px));
      hoverLine.setAttribute("visibility", "visible");

      if (tooltipEl) {
        const rows = [
          "<div><strong>" + formatShortTime(best.iso) + " UTC</strong></div>",
          "<div style='color:#93C5FD'>Actual: " + (best.actual !== null ? best.actual.toFixed(s.digits) + " " + s.unit : "N/A") + "</div>",
          "<div style='color:#FFA800'>Timestral P50: " + (best.p50 !== null ? best.p50.toFixed(s.digits) + " " + s.unit : "N/A") + "</div>",
          "<div>P10 to P90: " + (best.p10 !== null ? best.p10.toFixed(s.digits) : "N/A") + " to " + (best.p90 !== null ? best.p90.toFixed(s.digits) : "N/A") + "</div>",
        ];
        if (show28m && best.m28 !== null) {
          rows.push("<div style='color:#C4B5FD'>Timestral 28M: " + best.m28.toFixed(s.digits) + " " + s.unit + "</div>");
        }
        if (showBaseline && best.base !== null) {
          rows.push("<div style='color:#CBD5E1'>Baseline P50: " + best.base.toFixed(s.digits) + " " + s.unit + "</div>");
        }
        if (best.err !== null) {
          const sign = best.err > 0 ? "+" : "";
          rows.push("<div>Signed Error: " + sign + best.err.toFixed(s.digits) + " " + s.unit + (best.miss ? " (MISS)" : "") + "</div>");
        }
        tooltipEl.innerHTML = rows.join("");
        tooltipEl.hidden = false;
        const cRect = mainContainer.getBoundingClientRect();
        const relX = evt.clientX - cRect.left;
        const relY = evt.clientY - cRect.top;
        const tipW = 215;
        tooltipEl.style.left = (relX + 14 + tipW > cRect.width ? Math.max(8, relX - tipW - 14) : relX + 14) + "px";
        tooltipEl.style.top = Math.max(8, Math.min(relY - 12, cRect.height - 135)) + "px";
      }
    });

    overlay.addEventListener("mouseleave", function () {
      hoverLine.setAttribute("visibility", "hidden");
      if (tooltipEl) tooltipEl.hidden = true;
    });

    mainContainer.appendChild(svg);

    // Bottom SVG: Residual Error Profile (Actual minus Timestral P50)
    subContainer.hidden = false;
    subContainer.innerHTML = "";
    const errVals = hzPts.map((p) => p.err).filter((v) => v !== null);
    const maxAbsErr = Math.max(...errVals.map((v) => Math.abs(v)), metric === "humidity" ? 2.0 : 0.5) * 1.18;
    const subH = 152;
    const subMargin = { top: 24, right: 26, bottom: 26, left: 60 };
    const subPlotW = width - subMargin.left - subMargin.right;
    const subPlotH = subH - subMargin.top - subMargin.bottom;
    const zeroY = subMargin.top + subPlotH / 2;
    const errYOf = (val) => zeroY - (val / maxAbsErr) * (subPlotH / 2);

    const subSvg = el("svg", {
      viewBox: "0 0 " + width + " " + subH,
      role: "img",
      "aria-label": "Signed residual error profile",
    });

    const subTitle = el("text", { x: subMargin.left, y: 15, fill: "#141414", "font-family": "ui-monospace, SF Mono, Menlo, monospace", "font-size": "11", "font-weight": "700" }, subSvg);
    subTitle.textContent = "RESIDUAL ERROR PROFILE (ACTUAL MINUS TIMESTRAL P50, " + s.unit + ")";

    [-maxAbsErr, 0, maxAbsErr].forEach((val) => {
      const y = errYOf(val);
      el("line", {
        x1: subMargin.left,
        x2: subMargin.left + subPlotW,
        y1: y,
        y2: y,
        stroke: val === 0 ? "#141414" : "#E6E1D6",
        "stroke-width": val === 0 ? 1.2 : 1,
      }, subSvg);
      const t = el("text", {
        x: subMargin.left - 8,
        y: y + 4,
        "text-anchor": "end",
        fill: "#4D4942",
        "font-family": "ui-monospace, SF Mono, Menlo, monospace",
        "font-size": "10",
      }, subSvg);
      t.textContent = (val > 0 ? "+" : "") + val.toFixed(metric === "humidity" ? 1 : 2);
    });

    el("rect", { x: subMargin.left, y: subMargin.top, width: subPlotW, height: subPlotH, fill: "none", stroke: "#141414", "stroke-width": 1 }, subSvg);

    const barW = Math.max(2, Math.min(10, (subPlotW / Math.max(hzPts.length, 1)) * 0.72));
    hzPts.forEach((p) => {
      if (p.err === null) return;
      const cx = xOf(p.tMs);
      const topY = p.err >= 0 ? errYOf(p.err) : zeroY;
      const h = Math.max(1, Math.abs(errYOf(p.err) - zeroY));
      const fill = p.miss ? "#E10500" : p.err >= 0 ? "#1D4ED8" : "#FF7000";
      el("rect", { x: cx - barW / 2, y: topY, width: barW, height: h, fill, opacity: "0.88" }, subSvg);
    });

    subContainer.appendChild(subSvg);
  }

  function renderAllWindowsCharts(mainContainer, subContainer, tooltipEl, traces, opts) {
    const { metric, showBaseline, show28m, showMisses } = opts;
    const sampleSeries = getTraceMetricSeries(traces[0], metric);
    const histKeepHours = typeof historyHours === "number" && historyHours > 0 ? historyHours : 0;
    if (histKeepHours > 0 && histTimes.length > 0) {
      let lastHistMs = null;
      for (let i = histTimes.length - 1; i >= 0; i--) {
        const parsed = Date.parse(histTimes[i]);
        if (!Number.isNaN(parsed)) {
          lastHistMs = parsed;
          break;
        }
      }
      if (lastHistMs !== null) {
        const cutoffMs = lastHistMs - histKeepHours * 3600 * 1000;
        const nextTimes = [];
        const nextVals = [];
        for (let i = 0; i < histTimes.length; i++) {
          const parsed = Date.parse(histTimes[i]);
          if (!Number.isNaN(parsed) && parsed >= cutoffMs) {
            nextTimes.push(histTimes[i]);
            nextVals.push(histVals[i]);
          }
        }
        if (nextTimes.length >= 16) {
          histTimes = nextTimes;
          histVals = nextVals;
        } else if (histTimes.length > 16) {
          const startIdx = histTimes.length - 16;
          histTimes = histTimes.slice(startIdx);
          histVals = histVals.slice(startIdx);
        }
      }
    }

    const allPoints = [];

    traces.forEach((tr) => {
      const s = getTraceMetricSeries(tr, metric);
      const hzTs = tr.horizon_timestamps || [];
      for (let i = 0; i < hzTs.length; i++) {
        const tMs = Date.parse(hzTs[i]);
        if (Number.isNaN(tMs)) continue;
        const actual = num(s.actual[i]);
        const p10 = num(s.p10[i]);
        const p50 = num(s.p50[i]);
        const p90 = num(s.p90[i]);
        const base = num(s.baseline[i]);
        const m28 = num(s.m28[i]);
        const miss = actual !== null && p10 !== null && p90 !== null && (actual < p10 || actual > p90);
        allPoints.push({
          win: tr.window_index,
          iso: hzTs[i],
          tMs,
          actual,
          p10,
          p50,
          p90,
          base,
          m28,
          miss,
          err: actual !== null && p50 !== null ? actual - p50 : null,
        });
      }
    });

    if (allPoints.length === 0) {
      const emptyEl = mainContainer.querySelector(".chart-empty");
      if (emptyEl) {
        emptyEl.hidden = false;
        emptyEl.textContent = "No trace values available for this metric.";
      }
      subContainer.hidden = true;
      return;
    }

    const minT = Math.min(...allPoints.map((p) => p.tMs));
    const maxT = Math.max(...allPoints.map((p) => p.tMs));
    const spanT = Math.max(maxT - minT, 1);

    const yVals = [];
    allPoints.forEach((p) => {
      if (p.actual !== null) yVals.push(p.actual);
      if (p.p10 !== null) yVals.push(p.p10);
      if (p.p50 !== null) yVals.push(p.p50);
      if (p.p90 !== null) yVals.push(p.p90);
      if (showBaseline && p.base !== null) yVals.push(p.base);
      if (show28m && p.m28 !== null) yVals.push(p.m28);
    });
    let yMin = Math.min(...yVals);
    let yMax = Math.max(...yVals);
    const pad = Math.max((yMax - yMin) * 0.14, metric === "humidity" ? 2.0 : 0.6);
    yMin -= pad;
    yMax += pad;
    const ySpan = Math.max(yMax - yMin, 1e-6);

    const width = 1120;
    const height = 330;
    const margin = { top: 26, right: 26, bottom: 38, left: 60 };
    const plotW = width - margin.left - margin.right;
    const plotH = height - margin.top - margin.bottom;
    const xOf = (tMs) => margin.left + ((tMs - minT) / spanT) * plotW;
    const yOf = (val) => margin.top + plotH - ((val - yMin) / ySpan) * plotH;

    const svg = el("svg", {
      viewBox: "0 0 " + width + " " + height,
      role: "img",
      "aria-label": "All rolling windows stitched overview chart",
    });

    const grid = el("g", null, svg);
    for (let i = 0; i <= 5; i++) {
      const v = yMin + (i / 5) * ySpan;
      const y = yOf(v);
      el("line", { x1: margin.left, x2: margin.left + plotW, y1: y, y2: y, stroke: "#E6E1D6", "stroke-width": 1 }, grid);
      const t = el("text", { x: margin.left - 8, y: y + 4, "text-anchor": "end", fill: "#4D4942", "font-family": "ui-monospace, SF Mono, Menlo, monospace", "font-size": "11" }, grid);
      t.textContent = v.toFixed(metric === "humidity" ? 0 : 1);
    }

    const hourMs = 3600 * 1000;
    const multiDay = spanT >= 24 * hourMs;
    for (let i = 0; i <= 6; i++) {
      let tk = minT + (i / 6) * spanT;
      if (multiDay && i > 0 && i < 6) tk = Math.round(tk / hourMs) * hourMs;
      const x = xOf(tk);
      el("line", { x1: x, x2: x, y1: margin.top, y2: margin.top + plotH, stroke: "#F0ECE3", "stroke-width": 1 }, grid);
      const lbl = el("text", {
        x,
        y: margin.top + plotH + 22,
        "text-anchor": i === 0 ? "start" : i === 6 ? "end" : "middle",
        fill: "#4D4942",
        "font-family": "ui-monospace, SF Mono, Menlo, monospace",
        "font-size": "11",
      }, grid);
      lbl.textContent = formatTickTime(new Date(tk).toISOString(), spanT);
    }

    const title = el("text", { x: margin.left, y: 15, fill: "#141414", "font-family": "ui-monospace, SF Mono, Menlo, monospace", "font-size": "11", "font-weight": "700" }, grid);
    title.textContent = "ALL WINDOWS OVERVIEW | " + sampleSeries.label.toUpperCase() + " (" + sampleSeries.unit + ") STITCHED ROLLING FORECASTS";

    el("rect", { x: margin.left, y: margin.top, width: plotW, height: plotH, fill: "none", stroke: "#141414", "stroke-width": 1 }, grid);

    // Draw each window band and lines cleanly
    traces.forEach((tr) => {
      const s = getTraceMetricSeries(tr, metric);
      const hzTs = tr.horizon_timestamps || [];
      const wPts = [];
      for (let i = 0; i < hzTs.length; i++) {
        const tMs = Date.parse(hzTs[i]);
        if (Number.isNaN(tMs)) continue;
        wPts.push({
          tMs,
          actual: num(s.actual[i]),
          p10: num(s.p10[i]),
          p50: num(s.p50[i]),
          p90: num(s.p90[i]),
          base: num(s.baseline[i]),
          m28: num(s.m28[i]),
        });
      }
      if (wPts.length === 0) return;

      const ox = xOf(wPts[0].tMs);
      el("line", { x1: ox, x2: ox, y1: margin.top, y2: margin.top + plotH, stroke: "#FFA800", "stroke-width": 1, "stroke-dasharray": "3,3" }, svg);
      const wTag = el("text", { x: ox + 3, y: margin.top + 12, fill: "#A84A00", "font-family": "ui-monospace, SF Mono, Menlo, monospace", "font-size": "10", "font-weight": "700" }, svg);
      wTag.textContent = "W" + tr.window_index;

      const fan = wPts.filter((p) => p.p10 !== null && p.p90 !== null);
      if (fan.length > 0) {
        const upper = fan.map((p) => xOf(p.tMs).toFixed(1) + "," + yOf(p.p90).toFixed(1));
        const lower = fan.slice().reverse().map((p) => xOf(p.tMs).toFixed(1) + "," + yOf(p.p10).toFixed(1));
        el("polygon", { points: upper.concat(lower).join(" "), fill: "#FFA800", "fill-opacity": "0.22", stroke: "#FF7000", "stroke-width": 0.7 }, svg);
      }

      if (showBaseline) {
        const bPts = wPts.filter((p) => p.base !== null);
        if (bPts.length > 1) {
          const d = bPts.map((p, i) => (i === 0 ? "M" : "L") + xOf(p.tMs).toFixed(1) + "," + yOf(p.base).toFixed(1)).join(" ");
          el("path", { d, fill: "none", stroke: "#64748B", "stroke-width": 1.2, "stroke-dasharray": "4,3", opacity: "0.8" }, svg);
        }
      }

      if (show28m) {
        const mPts = wPts.filter((p) => p.m28 !== null);
        if (mPts.length > 1) {
          const d = mPts.map((p, i) => (i === 0 ? "M" : "L") + xOf(p.tMs).toFixed(1) + "," + yOf(p.m28).toFixed(1)).join(" ");
          el("path", { d, fill: "none", stroke: "#6D28D9", "stroke-width": 1.4, "stroke-dasharray": "5,3", opacity: "0.9" }, svg);
        }
      }

      const p50Pts = wPts.filter((p) => p.p50 !== null);
      if (p50Pts.length > 1) {
        const d = p50Pts.map((p, i) => (i === 0 ? "M" : "L") + xOf(p.tMs).toFixed(1) + "," + yOf(p.p50).toFixed(1)).join(" ");
        el("path", { d, fill: "none", stroke: "#FF4200", "stroke-width": 1.9 }, svg);
      }

      const aPts = wPts.filter((p) => p.actual !== null);
      if (aPts.length > 1) {
        const d = aPts.map((p, i) => (i === 0 ? "M" : "L") + xOf(p.tMs).toFixed(1) + "," + yOf(p.actual).toFixed(1)).join(" ");
        el("path", { d, fill: "none", stroke: "#1D4ED8", "stroke-width": 1.9 }, svg);
      }

      if (showMisses) {
        wPts.forEach((p) => {
          if (p.actual !== null && p.p10 !== null && p.p90 !== null && (p.actual < p.p10 || p.actual > p.p90)) {
            drawDiamond(svg, xOf(p.tMs), yOf(p.actual), 3.6, "#E10500", "#141414");
          }
        });
      }
    });

    const hoverLine = el("line", { x1: 0, x2: 0, y1: margin.top, y2: margin.top + plotH, stroke: "#141414", "stroke-width": 1, "stroke-dasharray": "2,2", visibility: "hidden" }, svg);
    const overlay = el("rect", { x: margin.left, y: margin.top, width: plotW, height: plotH, fill: "transparent", cursor: "crosshair" }, svg);

    overlay.addEventListener("mousemove", function (evt) {
      const rect = svg.getBoundingClientRect();
      const svgX = ((evt.clientX - rect.left) / rect.width) * width;
      const targetMs = minT + ((svgX - margin.left) / plotW) * spanT;
      let best = null;
      let bestDiff = Infinity;
      allPoints.forEach((p) => {
        const diff = Math.abs(p.tMs - targetMs);
        if (diff < bestDiff) {
          bestDiff = diff;
          best = p;
        }
      });
      if (!best) return;
      const px = xOf(best.tMs);
      hoverLine.setAttribute("x1", String(px));
      hoverLine.setAttribute("x2", String(px));
      hoverLine.setAttribute("visibility", "visible");
      if (tooltipEl) {
        const rows = [
          "<div><strong>W" + best.win + " | " + formatShortTime(best.iso) + " UTC</strong></div>",
          "<div style='color:#93C5FD'>Actual: " + (best.actual !== null ? best.actual.toFixed(sampleSeries.digits) + " " + sampleSeries.unit : "N/A") + "</div>",
          "<div style='color:#FFA800'>Timestral P50: " + (best.p50 !== null ? best.p50.toFixed(sampleSeries.digits) + " " + sampleSeries.unit : "N/A") + "</div>",
          "<div>P10 to P90: " + (best.p10 !== null ? best.p10.toFixed(sampleSeries.digits) : "N/A") + " to " + (best.p90 !== null ? best.p90.toFixed(sampleSeries.digits) : "N/A") + "</div>",
        ];
        if (best.err !== null) {
          rows.push("<div>Signed Error: " + (best.err > 0 ? "+" : "") + best.err.toFixed(sampleSeries.digits) + " " + sampleSeries.unit + (best.miss ? " (MISS)" : "") + "</div>");
        }
        tooltipEl.innerHTML = rows.join("");
        tooltipEl.hidden = false;
        const cRect = mainContainer.getBoundingClientRect();
        const relX = evt.clientX - cRect.left;
        const relY = evt.clientY - cRect.top;
        const tipW = 215;
        tooltipEl.style.left = (relX + 14 + tipW > cRect.width ? Math.max(8, relX - tipW - 14) : relX + 14) + "px";
        tooltipEl.style.top = Math.max(8, Math.min(relY - 12, cRect.height - 115)) + "px";
      }
    });
    overlay.addEventListener("mouseleave", function () {
      hoverLine.setAttribute("visibility", "hidden");
      if (tooltipEl) tooltipEl.hidden = true;
    });
    mainContainer.appendChild(svg);

    // Bottom SVG: Per window grouped MAE bars + 80% coverage badges
    subContainer.hidden = false;
    subContainer.innerHTML = "";
    const subH = 192;
    const subM = { top: 28, right: 26, bottom: 48, left: 60 };
    const subW = width - subM.left - subM.right;
    const subPH = subH - subM.top - subM.bottom;

    const barGroups = traces.map((tr) => {
      const s = getTraceMetricSeries(tr, metric);
      let m28Mae = null;
      const pairs = [];
      for (let i = 0; i < (s.actual || []).length; i++) {
        const a = num(s.actual[i]);
        const m = num(s.m28[i]);
        if (a !== null && m !== null) pairs.push(Math.abs(a - m));
      }
      if (pairs.length > 0) {
        m28Mae = pairs.reduce((acc, v) => acc + v, 0) / pairs.length;
      }
      return {
        label: "W" + tr.window_index,
        m5: s.mae !== null ? s.mae : 0,
        m28: m28Mae,
        base: s.baseMae !== null ? s.baseMae : 0,
        cov: s.cov,
      };
    });

    const maxMae = Math.max(
      ...barGroups.map((g) => Math.max(g.m5, g.m28 || 0, g.base)),
      metric === "humidity" ? 2.0 : 0.5
    ) * 1.22;

    const subSvg = el("svg", {
      viewBox: "0 0 " + width + " " + subH,
      role: "img",
      "aria-label": "Per window MAE comparison chart",
    });

    const subTitle = el("text", { x: subM.left, y: 16, fill: "#141414", "font-family": "ui-monospace, SF Mono, Menlo, monospace", "font-size": "11", "font-weight": "700" }, subSvg);
    subTitle.textContent = "PER WINDOW MAE (" + sampleSeries.unit + "): TIMESTRAL 5M ORANGE, 28M VIOLET, BASELINE CHARCOAL";

    for (let i = 0; i <= 4; i++) {
      const v = (i / 4) * maxMae;
      const y = subM.top + subPH - (v / maxMae) * subPH;
      el("line", { x1: subM.left, x2: subM.left + subW, y1: y, y2: y, stroke: i === 0 ? "#141414" : "#E6E1D6", "stroke-width": 1 }, subSvg);
      const t = el("text", { x: subM.left - 8, y: y + 4, "text-anchor": "end", fill: "#4D4942", "font-family": "ui-monospace, SF Mono, Menlo, monospace", "font-size": "10" }, subSvg);
      t.textContent = v.toFixed(metric === "humidity" ? 1 : 2);
    }

    const groupW = subW / Math.max(barGroups.length, 1);
    barGroups.forEach((g, idx) => {
      const cx = subM.left + idx * groupW + groupW / 2;
      const series = [{ val: g.m5, fill: "#FF7000" }];
      if (show28m && g.m28 !== null) series.push({ val: g.m28, fill: "#6D28D9" });
      if (showBaseline) series.push({ val: g.base, fill: "#141414" });
      const bW = Math.min(22, Math.max(8, (groupW * 0.62) / series.length));
      const totalBW = bW * series.length + (series.length - 1) * 3;
      const startX = cx - totalBW / 2;

      series.forEach((item, sIdx) => {
        const h = Math.max(2, (item.val / maxMae) * subPH);
        el("rect", {
          x: startX + sIdx * (bW + 3),
          y: subM.top + subPH - h,
          width: bW,
          height: h,
          fill: item.fill,
          stroke: "#141414",
          "stroke-width": 0.7,
        }, subSvg);
      });

      const wLbl = el("text", { x: cx, y: subM.top + subPH + 16, "text-anchor": "middle", fill: "#141414", "font-family": "ui-monospace, SF Mono, Menlo, monospace", "font-size": "11", "font-weight": "700" }, subSvg);
      wLbl.textContent = g.label;

      if (g.cov !== null) {
        const cLbl = el("text", {
          x: cx,
          y: subM.top + subPH + 31,
          "text-anchor": "middle",
          fill: g.cov >= 70 && g.cov <= 92 ? "#1F6B3B" : "#A84A00",
          "font-family": "ui-monospace, SF Mono, Menlo, monospace",
          "font-size": "10",
          "font-weight": "600",
        }, subSvg);
        cLbl.textContent = "Cov " + Math.round(g.cov) + "%";
      }
    });

    subContainer.appendChild(subSvg);
  }

  function renderBacktestExplorer(mainContainer, subContainer, tooltipEl, report, opts) {
    const oldSvg = mainContainer.querySelector("svg");
    if (oldSvg) oldSvg.remove();
    const emptyEl = mainContainer.querySelector(".chart-empty");

    const traces = report && Array.isArray(report.window_traces) ? report.window_traces : [];
    if (traces.length === 0) {
      if (emptyEl) {
        emptyEl.hidden = false;
        emptyEl.textContent = "No window traces loaded yet. Click Run Backtest to generate visual rolling traces.";
      }
      subContainer.hidden = true;
      subContainer.innerHTML = "";
      return;
    }

    if (emptyEl) emptyEl.hidden = true;

    if (opts.selectedWindow === "all") {
      renderAllWindowsCharts(mainContainer, subContainer, tooltipEl, traces, opts);
    } else {
      const idx = Number(opts.selectedWindow);
      const trace = traces.find((t) => Number(t.window_index) === idx) || traces[0];
      renderSingleWindowCharts(mainContainer, subContainer, tooltipEl, trace, opts);
    }
  }

  function renderImputationChart(container, report, tooltipEl, opts) {
    const oldSvg = container.querySelector("svg");
    if (oldSvg) oldSvg.remove();
    const emptyEl = container.querySelector(".chart-empty");
    if (tooltipEl) tooltipEl.hidden = true;

    const labels = Object.assign(
      {
        title: "TEMPERATURE (°C) OUTAGE RECONSTRUCTION",
        simulatedGap: "SIMULATED OUTAGE",
        sensorDropout: "SENSOR DROPOUT",
        measured: "Measured",
        missing: "Missing reading",
        bidir: "Bidirectional P50",
        band: "P10 to P90",
        linear: "Linear",
        truth: "Ground Truth",
      },
      opts || {}
    );

    if (!report || !Array.isArray(report.timestamps) || report.timestamps.length === 0) {
      if (emptyEl) {
        emptyEl.hidden = false;
        emptyEl.textContent = "No imputation report loaded yet.";
      }
      return;
    }

    const tempGaps = (report.gaps || []).filter((g) => g.metric === "temperature_c");
    if (tempGaps.length === 0) {
      if (emptyEl) {
        emptyEl.hidden = false;
        emptyEl.textContent = "No contiguous temperature dropouts detected in the current window.";
      }
      return;
    }

    if (emptyEl) emptyEl.hidden = true;
    const gap = tempGaps[0];
    const allTs = report.timestamps;
    const obs = report.observed_temp_c || [];
    const gapStartMs = Date.parse(gap.start_ts);
    const gapEndMs = Date.parse(gap.end_ts);

    // Zoom around the first reconstructed gap with generous observed context on both sides
    const marginSteps = Math.max(28, Math.round(gap.missing_steps * 1.5));
    let startIdx = 0;
    let endIdx = allTs.length - 1;
    for (let i = 0; i < allTs.length; i++) {
      const tMs = Date.parse(allTs[i]);
      if (tMs >= gapStartMs) {
        startIdx = Math.max(0, i - marginSteps);
        break;
      }
    }
    for (let i = allTs.length - 1; i >= 0; i--) {
      const tMs = Date.parse(allTs[i]);
      if (tMs <= gapEndMs) {
        endIdx = Math.min(allTs.length - 1, i + marginSteps);
        break;
      }
    }

    const viewPts = [];
    for (let i = startIdx; i <= endIdx; i++) {
      const tMs = Date.parse(allTs[i]);
      if (Number.isNaN(tMs)) continue;
      viewPts.push({ iso: allTs[i], tMs, obs: num(obs[i]) });
    }
    const gPts = [];
    for (let i = 0; i < (gap.timestamps || []).length; i++) {
      const tMs = Date.parse(gap.timestamps[i]);
      if (Number.isNaN(tMs)) continue;
      gPts.push({
        iso: gap.timestamps[i],
        tMs,
        p10: num(gap.p10[i]),
        p50: num(gap.p50[i]),
        p90: num(gap.p90[i]),
        lin: num(gap.linear_p50[i]),
        gt: Array.isArray(gap.ground_truth) ? num(gap.ground_truth[i]) : null,
      });
    }

    const minT = viewPts.length ? viewPts[0].tMs : gapStartMs;
    const maxT = viewPts.length ? viewPts[viewPts.length - 1].tMs : gapEndMs;
    const spanT = Math.max(maxT - minT, 1);

    const yVals = [];
    viewPts.forEach((p) => { if (p.obs !== null) yVals.push(p.obs); });
    gPts.forEach((p) => {
      if (p.p10 !== null) yVals.push(p.p10);
      if (p.p90 !== null) yVals.push(p.p90);
      if (p.lin !== null) yVals.push(p.lin);
      if (p.gt !== null) yVals.push(p.gt);
    });
    if (yVals.length === 0) yVals.push(0, 1);
    let yMin = Math.min(...yVals);
    let yMax = Math.max(...yVals);
    const pad = Math.max((yMax - yMin) * 0.14, 0.5);
    yMin -= pad;
    yMax += pad;
    const ySpan = Math.max(yMax - yMin, 1e-6);

    const width = 680;
    const height = 270;
    const margin = { top: 24, right: 18, bottom: 34, left: 48 };
    const plotW = width - margin.left - margin.right;
    const plotH = height - margin.top - margin.bottom;
    const xOf = (tMs) => margin.left + ((tMs - minT) / spanT) * plotW;
    const yOf = (val) => margin.top + plotH - ((val - yMin) / ySpan) * plotH;

    const svg = el("svg", {
      viewBox: "0 0 " + width + " " + height,
      role: "img",
      "aria-label": "Bidirectional Timestral outage imputation chart",
    });

    for (let i = 0; i <= 4; i++) {
      const v = yMin + (i / 4) * ySpan;
      const y = yOf(v);
      el("line", { x1: margin.left, x2: margin.left + plotW, y1: y, y2: y, stroke: "#E6E1D6", "stroke-width": 1 }, svg);
      const t = el("text", { x: margin.left - 7, y: y + 4, "text-anchor": "end", fill: "#4D4942", "font-family": "ui-monospace, SF Mono, Menlo, monospace", "font-size": "10" }, svg);
      t.textContent = v.toFixed(1);
    }

    // Shaded missing window backdrop
    const gx1 = xOf(gapStartMs);
    const gx2 = Math.max(gx1 + 2, xOf(gapEndMs));
    el("rect", { x: gx1, y: margin.top, width: gx2 - gx1, height: plotH, fill: "#FFF4E5" }, svg);
    el("line", { x1: gx1, x2: gx1, y1: margin.top, y2: margin.top + plotH, stroke: "#FF7000", "stroke-width": 1, "stroke-dasharray": "3,3" }, svg);
    el("line", { x1: gx2, x2: gx2, y1: margin.top, y2: margin.top + plotH, stroke: "#FF7000", "stroke-width": 1, "stroke-dasharray": "3,3" }, svg);

    const gLbl = el("text", { x: (gx1 + gx2) / 2, y: margin.top + 12, "text-anchor": "middle", fill: "#A84A00", "font-family": "ui-monospace, SF Mono, Menlo, monospace", "font-size": "9", "font-weight": "700" }, svg);
    gLbl.textContent = report.simulated_gap ? labels.simulatedGap : labels.sensorDropout;

    el("rect", { x: margin.left, y: margin.top, width: plotW, height: plotH, fill: "none", stroke: "#141414", "stroke-width": 1 }, svg);

    // Observed segments split across NaN gaps
    let seg = [];
    const flushSeg = () => {
      if (seg.length > 1) {
        const d = seg.map((p, i) => (i === 0 ? "M" : "L") + xOf(p.tMs).toFixed(1) + "," + yOf(p.obs).toFixed(1)).join(" ");
        el("path", { d, fill: "none", stroke: "#141414", "stroke-width": 1.8 }, svg);
      }
      seg = [];
    };
    viewPts.forEach((p) => {
      if (p.obs !== null) seg.push(p);
      else flushSeg();
    });
    flushSeg();

    // P10 to P90 bidirectional fan
    if (gPts.length > 1) {
      const upper = gPts.map((p) => xOf(p.tMs).toFixed(1) + "," + yOf(p.p90).toFixed(1));
      const lower = gPts.slice().reverse().map((p) => xOf(p.tMs).toFixed(1) + "," + yOf(p.p10).toFixed(1));
      el("polygon", {
        points: upper.concat(lower).join(" "),
        fill: "#FFA800",
        "fill-opacity": "0.32",
        stroke: "#FF7000",
        "stroke-width": 1,
      }, svg);

      const linD = gPts.map((p, i) => (i === 0 ? "M" : "L") + xOf(p.tMs).toFixed(1) + "," + yOf(p.lin).toFixed(1)).join(" ");
      el("path", { d: linD, fill: "none", stroke: "#64748B", "stroke-width": 1.7, "stroke-dasharray": "5,4" }, svg);

      const gtPts = gPts.filter((p) => p.gt !== null);
      if (gtPts.length > 1) {
        const gtD = gtPts.map((p, i) => (i === 0 ? "M" : "L") + xOf(p.tMs).toFixed(1) + "," + yOf(p.gt).toFixed(1)).join(" ");
        el("path", { d: gtD, fill: "none", stroke: "#1D4ED8", "stroke-width": 1.8, "stroke-dasharray": "2,2" }, svg);
      }

      const p50D = gPts.map((p, i) => (i === 0 ? "M" : "L") + xOf(p.tMs).toFixed(1) + "," + yOf(p.p50).toFixed(1)).join(" ");
      el("path", { d: p50D, fill: "none", stroke: "#E10500", "stroke-width": 2.2 }, svg);
    }

    const title = el("text", { x: margin.left, y: 14, fill: "#141414", "font-family": "ui-monospace, SF Mono, Menlo, monospace", "font-size": "10", "font-weight": "700" }, svg);
    title.textContent = labels.title;

    for (let i = 0; i <= 4; i++) {
      const tk = minT + (i / 4) * spanT;
      const lbl = el("text", {
        x: xOf(tk),
        y: margin.top + plotH + 20,
        "text-anchor": i === 0 ? "start" : i === 4 ? "end" : "middle",
        fill: "#4D4942",
        "font-family": "ui-monospace, SF Mono, Menlo, monospace",
        "font-size": "10",
      }, svg);
      lbl.textContent = formatTickTime(new Date(tk).toISOString(), spanT);
    }

    // Hover crosshair and tooltip
    const hoverLine = el("line", {
      x1: margin.left,
      x2: margin.left,
      y1: margin.top,
      y2: margin.top + plotH,
      stroke: "#4D4942",
      "stroke-width": 1,
      "stroke-dasharray": "2,2",
      visibility: "hidden",
    }, svg);
    const hoverDot = el("circle", {
      cx: 0,
      cy: 0,
      r: 3.5,
      fill: "#FF7000",
      stroke: "#141414",
      "stroke-width": 1,
      visibility: "hidden",
    }, svg);

    const gapMap = new Map();
    gPts.forEach((gp) => gapMap.set(gp.tMs, gp));
    const lookupPts = viewPts.map((vp) => ({
      tMs: vp.tMs,
      iso: vp.iso,
      obs: vp.obs,
      gap: gapMap.get(vp.tMs) || null,
    }));

    const overlay = el("rect", {
      x: margin.left,
      y: margin.top,
      width: plotW,
      height: plotH,
      fill: "transparent",
      cursor: "crosshair",
    }, svg);

    overlay.addEventListener("mousemove", function (evt) {
      if (lookupPts.length === 0) return;
      const rect = svg.getBoundingClientRect();
      const svgX = ((evt.clientX - rect.left) / rect.width) * width;
      const targetT = minT + ((svgX - margin.left) / plotW) * spanT;
      let nearest = lookupPts[0];
      let bestDiff = Math.abs(nearest.tMs - targetT);
      for (let i = 1; i < lookupPts.length; i++) {
        const diff = Math.abs(lookupPts[i].tMs - targetT);
        if (diff < bestDiff) {
          bestDiff = diff;
          nearest = lookupPts[i];
        }
      }
      const nx = xOf(nearest.tMs);
      hoverLine.setAttribute("x1", nx.toFixed(1));
      hoverLine.setAttribute("x2", nx.toFixed(1));
      hoverLine.setAttribute("visibility", "visible");

      const dotVal = nearest.gap && nearest.gap.p50 !== null ? nearest.gap.p50 : nearest.obs;
      if (dotVal !== null) {
        hoverDot.setAttribute("cx", nx.toFixed(1));
        hoverDot.setAttribute("cy", yOf(dotVal).toFixed(1));
        hoverDot.setAttribute("visibility", "visible");
      } else {
        hoverDot.setAttribute("visibility", "hidden");
      }

      if (tooltipEl) {
        const rows = ["<div class='tt-time'>" + formatShortTime(nearest.iso) + " UTC</div>"];
        if (nearest.gap) {
          rows.push("<div>" + labels.bidir + ": <strong>" + (nearest.gap.p50 !== null ? nearest.gap.p50.toFixed(2) + " °C" : "N/A") + "</strong></div>");
          if (nearest.gap.p10 !== null && nearest.gap.p90 !== null) {
            rows.push("<div>" + labels.band + ": " + nearest.gap.p10.toFixed(2) + " to " + nearest.gap.p90.toFixed(2) + " °C</div>");
          }
          rows.push("<div>" + labels.linear + ": " + (nearest.gap.lin !== null ? nearest.gap.lin.toFixed(2) + " °C" : "N/A") + "</div>");
          if (nearest.gap.gt !== null) {
            rows.push("<div>" + labels.truth + ": " + nearest.gap.gt.toFixed(2) + " °C</div>");
          }
        } else {
          rows.push("<div>" + labels.measured + ": <strong>" + (nearest.obs !== null ? nearest.obs.toFixed(2) + " °C" : labels.missing) + "</strong></div>");
        }
        tooltipEl.innerHTML = rows.join("");
        tooltipEl.hidden = false;
        const cRect = container.getBoundingClientRect();
        const relX = evt.clientX - cRect.left;
        const relY = evt.clientY - cRect.top;
        const tipW = tooltipEl.offsetWidth || 195;
        tooltipEl.style.left = (relX + 14 + tipW > cRect.width ? Math.max(8, relX - tipW - 14) : relX + 14) + "px";
        tooltipEl.style.top = Math.max(8, Math.min(relY - 12, cRect.height - 110)) + "px";
      }
    });

    overlay.addEventListener("mouseleave", function () {
      hoverLine.setAttribute("visibility", "hidden");
      hoverDot.setAttribute("visibility", "hidden");
      if (tooltipEl) tooltipEl.hidden = true;
    });

    container.appendChild(svg);
  }

  function renderWindowSparkline(container, telemetrySeries, opts) {
    if (!container) return;
    container.innerHTML = "";
    const pts = Array.isArray(telemetrySeries) ? telemetrySeries.slice(-32) : [];
    const valid = pts
      .map((p, idx) => ({ idx, iso: p.timestamp, val: num(p.temperature_c) }))
      .filter((p) => p.val !== null);

    if (valid.length < 2) {
      container.hidden = true;
      return;
    }

    const cave = opts && opts.cave ? opts.cave : null;
    const titleText = opts && opts.title ? opts.title : "CLASSIFIED WINDOW (32 STEPS)";
    const vals = valid.map((p) => p.val);
    let yMin = Math.min(...vals);
    let yMax = Math.max(...vals);
    const delta = yMax - yMin;
    let targetLow = null;
    let targetHigh = null;
    if (cave && typeof cave.target_temp_c === "number" && typeof cave.temp_tolerance_c === "number") {
      targetLow = cave.target_temp_c - cave.temp_tolerance_c;
      targetHigh = cave.target_temp_c + cave.temp_tolerance_c;
      yMin = Math.min(yMin, targetLow);
      yMax = Math.max(yMax, targetHigh);
    }
    const pad = Math.max((yMax - yMin) * 0.16, 0.35);
    yMin -= pad;
    yMax += pad;
    const ySpan = Math.max(yMax - yMin, 1e-6);

    const width = 520;
    const height = 112;
    const margin = { top: 22, right: 14, bottom: 20, left: 40 };
    const plotW = width - margin.left - margin.right;
    const plotH = height - margin.top - margin.bottom;
    const xMax = Math.max(pts.length - 1, 1);
    const xOf = (idx) => margin.left + (idx / xMax) * plotW;
    const yOf = (val) => margin.top + plotH - ((val - yMin) / ySpan) * plotH;

    const svg = el("svg", {
      viewBox: "0 0 " + width + " " + height,
      role: "img",
      "aria-label": "Classified window temperature sparkline",
    });

    if (targetLow !== null && targetHigh !== null) {
      const tyTop = yOf(targetHigh);
      const tyBot = yOf(targetLow);
      el("rect", {
        x: margin.left,
        y: tyTop,
        width: plotW,
        height: Math.max(tyBot - tyTop, 1),
        fill: "#ECF5EE",
        "fill-opacity": "0.55",
      }, svg);
    }

    const lineD = valid
      .map((p, i) => (i === 0 ? "M" : "L") + xOf(p.idx).toFixed(1) + "," + yOf(p.val).toFixed(1))
      .join(" ");
    el("path", { d: lineD, fill: "none", stroke: "#141414", "stroke-width": 1.8 }, svg);

    const lastPt = valid[valid.length - 1];
    el("circle", { cx: xOf(lastPt.idx), cy: yOf(lastPt.val), r: 3, fill: "#FF7000" }, svg);

    const minT = el("text", { x: margin.left - 6, y: yOf(Math.min(...vals)) + 3, "text-anchor": "end", fill: "#4D4942", "font-family": "ui-monospace, SF Mono, Menlo, monospace", "font-size": "9.5" }, svg);
    minT.textContent = Math.min(...vals).toFixed(1);
    const maxT = el("text", { x: margin.left - 6, y: yOf(Math.max(...vals)) + 3, "text-anchor": "end", fill: "#4D4942", "font-family": "ui-monospace, SF Mono, Menlo, monospace", "font-size": "9.5" }, svg);
    maxT.textContent = Math.max(...vals).toFixed(1);

    const header = el("text", { x: margin.left, y: 13, fill: "#4D4942", "font-family": "ui-monospace, SF Mono, Menlo, monospace", "font-size": "9.5", "font-weight": "700" }, svg);
    header.textContent = titleText + " | DELTA " + delta.toFixed(2) + " °C";

    const firstLbl = el("text", { x: margin.left, y: height - 5, fill: "#4D4942", "font-family": "ui-monospace, SF Mono, Menlo, monospace", "font-size": "9" }, svg);
    firstLbl.textContent = formatShortTime(valid[0].iso);
    const lastLbl = el("text", { x: margin.left + plotW, y: height - 5, "text-anchor": "end", fill: "#4D4942", "font-family": "ui-monospace, SF Mono, Menlo, monospace", "font-size": "9" }, svg);
    lastLbl.textContent = formatShortTime(lastPt.iso);

    container.appendChild(svg);
    container.hidden = false;
  }

  window.CheesestralCharts = {
    renderForecastChart,
    renderBacktestBarChart,
    renderBacktestExplorer,
    renderImputationChart,
    renderWindowSparkline,
    getTraceMetricSeries,
  };
})();
