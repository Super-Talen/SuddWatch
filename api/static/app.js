/* SuddWatch public page: everything shown comes from the API (/forecast/latest, /model) and static files. */
(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const pct = (p) => `${Math.round(p * 100)}%`;
  const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  const fmtDate = (iso, opts) => {
    const [y, m, d] = iso.split("-").map(Number);
    return `${d} ${MONTHS[m - 1]}${opts && opts.year ? " " + y : ""}`;
  };
  const fmtRange = (a, b) => (a.slice(0, 7) === b.slice(0, 7) ? `${Number(a.slice(8))}–${fmtDate(b)}` : `${fmtDate(a)} – ${fmtDate(b)}`);
  const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
  const getJSON = (url) => fetch(url).then((r) => { if (!r.ok) throw new Error(url + " " + r.status); return r.json(); });

  let threshold = 0.5, bins = [], map, layer, byCode = {}, layersByCode = {}, selected = null;

  function makeBins(t) {
    const edges = [0, 0.2, t, 0.6, 0.8, 1.0001];
    return edges.slice(0, -1).map((lo, i) => ({ lo, hi: edges[i + 1], color: `--p${i}`, alert: lo >= t }));
  }
  const binOf = (p) => bins.find((b) => p >= b.lo && p < b.hi) || bins[bins.length - 1];
  const colorOf = (p) => css(binOf(p).color);

  /* ---------- hero ---------- */
  function hero(fc) {
    const top = fc.forecasts[0];
    $("t-alerts").textContent = `${fc.counties_on_alert} of ${fc.forecasts.length}`;
    $("t-top").textContent = pct(top.probability);
    $("t-top-label").textContent = `highest risk: ${top.county}`;
    $("t-window").textContent = fmtRange(fc.forecast_window_start, fc.forecast_window_end);
    $("hero-lede").textContent = `Forecast issued ${fmtDate(fc.issue_date, { year: "numeric" })} from the latest satellite pass. ` +
      `It covers ${fmtDate(fc.forecast_window_start)} to ${fmtDate(fc.forecast_window_end, { year: "numeric" })}, 13 to 24 days ahead.`;
    $("f-window").textContent = `${fmtDate(fc.forecast_window_start)} and ${fmtDate(fc.forecast_window_end, { year: "numeric" })}`;
  }

  /* ---------- map ---------- */
  function styleFor(code) {
    const f = byCode[code];
    const state = $("state").value;
    const dim = state && f && f.state !== state;
    return {
      fillColor: f ? colorOf(f.probability) : css("--hairline"),
      fillOpacity: dim ? 0.18 : 0.9,
      color: code === selected ? css("--ink") : css("--county-line"),
      weight: code === selected ? 2.5 : 1,
    };
  }

  function tipHTML(f) {
    const div = el("div");
    div.appendChild(el("strong", null, f.county));
    div.appendChild(el("div", "tip-state", f.state));
    const p = el("div", null, `Flood chance: ${pct(f.probability)}`);
    div.appendChild(p);
    div.appendChild(el("div", null, f.alert ? "▲ Alert: above county normal expected" : "No alert"));
    return div;
  }

  function drawMap(geo) {
    // No background tiles: the county shapes carry the map, and the page needs no third-party tile service.
    map = L.map("map", { scrollWheelZoom: false, zoomSnap: 0.25, attributionControl: false, minZoom: 5, maxZoom: 9 });
    layer = L.geoJSON(geo, {
      style: (feat) => styleFor(feat.properties.adm2_pcode),
      onEachFeature: (feat, lyr) => {
        const code = feat.properties.adm2_pcode;
        layersByCode[code] = lyr;
        const f = byCode[code];
        if (f) lyr.bindTooltip(tipHTML(f), { sticky: true, className: "county-tip", direction: "top", offset: [0, -8] });
        lyr.on({
          mouseover: () => { if (code !== selected) lyr.setStyle({ weight: 2, color: css("--ink-2") }); lyr.bringToFront(); },
          mouseout: () => { lyr.setStyle(styleFor(code)); if (selected && layersByCode[selected]) layersByCode[selected].bringToFront(); },
          click: () => select(code, false),
        });
      },
    }).addTo(map);
    map.fitBounds(layer.getBounds(), { padding: [8, 8] });
    addEventListener("resize", () => map.invalidateSize());
  }

  function legend() {
    const box = $("legend");
    box.textContent = "";
    box.appendChild(el("span", null, "Flood chance"));
    const scale = el("div", "legend-scale");
    bins.forEach((b) => {
      const step = el("div", "legend-step" + (b.alert ? " alert" : ""));
      const sw = el("i"); sw.style.background = css(b.color);
      step.appendChild(sw);
      step.appendChild(el("span", null, `${Math.round(b.lo * 100)}–${Math.min(100, Math.round(b.hi * 100))}%`));
      scale.appendChild(step);
    });
    box.appendChild(scale);
    box.appendChild(el("span", null, `Alert from ${pct(threshold)}`));
  }

  /* ---------- list ---------- */
  function drawList(forecasts) {
    const state = $("state").value;
    const rows = forecasts.filter((f) => !state || f.state === state);
    const list = $("county-list");
    list.textContent = "";
    rows.forEach((f) => {
      const li = el("li");
      li.tabIndex = 0;
      li.dataset.code = f.county_pcode;
      if (f.county_pcode === selected) li.className = "selected";
      const name = el("div", "c-name", f.county);
      if (f.alert) name.appendChild(el("span", "pill", "▲ ALERT"));
      name.appendChild(el("span", "c-state", f.state));
      const bar = el("div", "c-bar"); const fill = el("i");
      fill.style.width = pct(f.probability); fill.style.background = colorOf(f.probability);
      bar.appendChild(fill);
      li.append(name, bar, el("div", "c-pct", pct(f.probability)));
      li.addEventListener("click", () => select(f.county_pcode, true));
      li.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); select(f.county_pcode, true); } });
      list.appendChild(li);
    });
    const on = rows.filter((f) => f.alert).length;
    $("list-count").textContent = `${on} of ${rows.length} on alert`;
  }

  function select(code, fromList) {
    const prev = selected;
    selected = code === selected ? null : code;
    [prev, selected].forEach((c) => c && layersByCode[c] && layersByCode[c].setStyle(styleFor(c)));
    document.querySelectorAll("#county-list li").forEach((li) => li.classList.toggle("selected", li.dataset.code === selected));
    if (!selected) return;
    loadExplain(selected);
    const lyr = layersByCode[selected];
    if (lyr) {
      lyr.bringToFront();
      if (fromList) { map.flyToBounds(lyr.getBounds(), { maxZoom: 8, duration: 0.6 }); lyr.openTooltip(lyr.getBounds().getCenter()); }
    }
    if (!fromList) {
      const li = document.querySelector(`#county-list li[data-code="${selected}"]`);
      if (li) li.scrollIntoView({ block: "nearest", behavior: "smooth" });
    }
  }

  /* ---------- model scores ---------- */
  function scores(card) {
    const t = card.test_metrics;
    const items = [
      [t.pr_auc.toFixed(2), "ranking skill (PR-AUC, 1 = perfect)"],
      [t.macro_f1_dynamic.toFixed(2), "balanced accuracy of alerts (Macro-F1)"],
      [pct(t.false_alarm_dynamic), "of non-flood cases wrongly alerted"],
      [t.ece_dynamic.toFixed(3), "calibration error (0 = probabilities exact)"],
    ];
    const box = $("scores");
    box.textContent = "";
    items.forEach(([v, label]) => { const s = el("div", "score"); s.append(el("b", null, v), el("span", null, label)); box.appendChild(s); });
    const p = el("p", "note", `Scores on the held-out test period (July 2025 – August 2026, ${t.rows.toLocaleString()} county forecasts).`);
    box.after(p);
  }

  /* ---------- photos ---------- */
  function figure(c, extra) {
    const fig = el("figure");
    const img = el("img"); img.src = c.src; img.alt = c.title; img.loading = "lazy";
    img.width = c.width; img.height = c.height;
    const cap = el("figcaption", null, extra || c.title);
    const small = el("small");
    small.append("Photo: ", c.author, " · ");
    const a = el("a", null, c.license); a.href = c.license_url; a.rel = "license noopener"; a.target = "_blank";
    small.append(a, " · ");
    const s = el("a", null, "source"); s.href = c.source_url; s.target = "_blank"; s.rel = "noopener";
    small.appendChild(s);
    cap.appendChild(small);
    fig.append(img, cap);
    return fig;
  }

  function photos(credits) {
    const by = Object.fromEntries(credits.map((c) => [c.key, c]));
    const h = by.jonglei_children;
    if (h) {
      const img = $("hero-img"); img.src = h.src; img.alt = h.title; img.hidden = false;
      const cr = $("hero-credit");
      cr.append(`${h.title}. Photo: ${h.author}, `);
      const a = el("a", null, h.license); a.href = h.license_url; a.target = "_blank"; a.rel = "license noopener";
      cr.appendChild(a); cr.hidden = false;
    }
    const why = ["maban_flooding", "health_facility"].filter((k) => by[k]);
    if (why.length) { why.forEach((k) => $("why-photos").appendChild(figure(by[k]))); $("why").hidden = false; }
    const ev = ["bentiu_before_after", "bentiu_from_space"].filter((k) => by[k]);
    if (ev.length) {
      const text = {
        bentiu_before_after: "The same area around Bentiu on 21 November 2020 (left) and 26 November 2021 (right). In this false-colour image, floodwater shows as dark blue: a year later it covers much of the land south and west of the town.",
        bentiu_from_space: "A wider false-colour view of Bentiu and the wetlands and river channels around it, published by ESA in 2023.",
      };
      ev.forEach((k) => $("evidence-photos").appendChild(figure(by[k], text[k])));
      $("evidence").hidden = false;
    }
    if (credits.length) {
      const f = $("credits");
      f.appendChild(el("p", null, "Photographs and satellite images, used under their licenses (not modified apart from resizing):"));
      const ul = el("ul");
      credits.forEach((c) => {
        const li = el("li"); li.append(`${c.title}: ${c.author}, `);
        const a = el("a", null, c.license); a.href = c.license_url; a.target = "_blank"; a.rel = "license noopener";
        li.append(a, ", via ");
        const s = el("a", null, "Wikimedia Commons"); s.href = c.source_url; s.target = "_blank"; s.rel = "noopener";
        li.appendChild(s); ul.appendChild(li);
      });
      f.appendChild(ul);
    }
  }

  /* ---------- why this forecast? ---------- */
  const SVGNS = "http://www.w3.org/2000/svg";
  const svgEl = (tag, attrs, parent) => {
    const e = document.createElementNS(SVGNS, tag);
    Object.entries(attrs || {}).forEach(([k, v]) => e.setAttribute(k, v));
    if (parent) parent.appendChild(e);
    return e;
  };
  const MONTH_NAMES = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
  // history columns: issue_date, split, water_frac, water_frac_days, rain_36d_mm, y_flood_2_4wk, p_forecast
  const H = { date: 0, water: 2, age: 3, rain: 4, y: 5, p: 6 };
  const histCache = {};
  let explainCode = null, explainData = null, rangeN = 90, guides = [];
  const fmtPct = (v, d) => v == null ? "–" : `${(100 * v).toFixed(d == null ? 0 : d)}%`;
  const fmtWater = (v) => v == null ? "not imaged" : `${(100 * v) < 0.1 ? (100 * v).toFixed(2) : (100 * v).toFixed(1)}%`;

  function flowItem(k, v, d, cls) {
    const li = el("li", cls || "");
    li.append(el("span", "f-k", k), el("span", "f-v", v), el("span", "f-d", d));
    return li;
  }

  function renderExplain(e) {
    const thr = e.derived_features.county_flood_threshold_water_frac;
    const v = $("explain-verdict");
    v.textContent = "";
    v.append(`${e.county}, ${e.state}: `, el("b", null, pct(e.probability)),
      ` chance of being above the county's flood line on ${fmtDate(e.forecast_window_start)}–${fmtDate(e.forecast_window_end, { year: true })}. `);
    v.appendChild(el("span", e.alert ? "pill" : "", e.alert ? "▲ ALERT" : "No alert"));
    const month = MONTH_NAMES[Number(e.issue_date.slice(5, 7)) - 1];
    $("explain-normal").textContent = `In a normal ${month} for this county, the model would say ${pct(e.probability_if_conditions_were_normal)}. ` +
      `Data quality: ${e.data_quality}.`;
    $("explain-download").href = `/history/${e.county_pcode}?fmt=csv`;

    const d = e.derived_features, s = Object.fromEntries(e.decision_steps.map((x) => [x.step, x.value]));
    const flow = $("explain-flow");
    flow.textContent = "";
    const ratio = d.water_ratio_to_threshold;
    flow.append(
      flowItem("1 · Satellite measured", fmtWater(d.water_frac_used),
        `of floodable land under water on ${fmtDate(e.issue_date, { year: true })}. County flood line: ${fmtWater(thr)}, so ${ratio == null ? "–" : ratio.toFixed(1)}× the line. ` +
        `Radar data ${e.inputs.water_frac_days ?? "–"} days old; rain in the last 36 days ${Math.round(e.inputs.rain_36d_mm)} mm.`),
      flowItem("2 · Model score", s["model score"].toFixed(2), "200 gradient-boosted trees read the 26 features built from these inputs."),
      flowItem("3 · Calibrated", pct(s["calibrated probability"]), "Platt scaling turns the score into a probability that matches how often such scores came true."),
      flowItem("4 · Adjusted to today", pct(s["adjusted to the current flood rate"]),
        `The recent national flood rate is ${pct(e.flood_rates.recent_national)}, against ${pct(e.flood_rates.when_calibrated)} when calibrated, so the probability is raised accordingly.`),
      flowItem("5 · Decision", e.alert ? "ALERT" : "No alert", `Alert when the probability is at least ${pct(e.decision_threshold)} (chosen on validation data: best Macro-F1 with at most 15% false alarms).`,
        "final" + (e.alert ? " alert" : "")));

    const box = $("explain-drivers");
    box.textContent = "";
    const maxAbs = Math.max(10, ...e.drivers.map((x) => Math.abs(x.change_pct_points)));
    e.drivers.forEach((x) => {
      const row = el("div", "drv"), track = el("div", "drv-track"), bar = el("i", "drv-bar");
      const w = 50 * Math.abs(x.change_pct_points) / maxAbs;
      bar.style.width = `${w}%`;
      bar.style.left = x.change_pct_points >= 0 ? "50%" : `${50 - w}%`;
      bar.style.background = x.change_pct_points >= 0 ? css("--critical") : css("--accent");
      bar.title = `${x.driver}: ${x.change_pct_points > 0 ? "+" : ""}${x.change_pct_points} percentage points`;
      track.appendChild(bar);
      row.append(el("span", null, x.driver), track, el("span", "drv-val", `${x.change_pct_points > 0 ? "+" : ""}${x.change_pct_points} pts`));
      box.appendChild(row);
    });
    const legend = el("div", "hint", "Red: raises the flood probability. Blue: lowers it.");
    box.appendChild(legend);
  }

  /* three stacked time-series charts on one time axis, with a shared hover */
  function frame(container, rows, title, yMax, yFmt, h) {
    container.textContent = "";
    const W = Math.max(320, container.clientWidth || 700), pad = { l: 52, r: 16, t: 26, b: 22 };
    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${h}`, role: "img", "aria-label": title }, container);
    const t = svgEl("text", { x: 0, y: 14, fill: css("--ink"), "font-size": 13, "font-weight": 600 }, svg);
    t.textContent = title;
    const n = rows.length, step = (W - pad.l - pad.r) / n;
    const X = (i) => pad.l + (i + 0.5) * step, Y = (v) => h - pad.b - (v / yMax) * (h - pad.t - pad.b);
    [0, 0.5, 1].forEach((f) => {
      const yv = yMax * f;
      svgEl("line", { x1: pad.l, x2: W - pad.r, y1: Y(yv), y2: Y(yv), stroke: css("--hairline"), "stroke-width": 1 }, svg);
      const lab = svgEl("text", { x: pad.l - 6, y: Y(yv) + 4, "text-anchor": "end", fill: css("--muted"), "font-size": 11 }, svg);
      lab.textContent = yFmt(yv);
    });
    let lastYear = null;
    rows.forEach((r, i) => {
      const yr = r[H.date].slice(0, 4);
      if (yr !== lastYear) {
        if (lastYear !== null || r[H.date].slice(5, 7) === "01") {   // label a year where it starts
          svgEl("line", { x1: X(i) - step / 2, x2: X(i) - step / 2, y1: h - pad.b, y2: h - pad.b + 4, stroke: css("--muted") }, svg);
          const ty = svgEl("text", { x: X(i) - step / 2 + 3, y: h - 6, fill: css("--muted"), "font-size": 11 }, svg);
          ty.textContent = yr;
        }
        lastYear = yr;
      }
    });
    const guide = svgEl("line", { x1: 0, x2: 0, y1: pad.t, y2: h - pad.b, stroke: css("--ink-2"), "stroke-width": 1, visibility: "hidden" }, svg);
    guides.push({ guide, X });
    return { svg, X, Y, W, h, pad, step, n };
  }

  function hoverAt(i, rows, ev) {
    guides.forEach((g) => { g.guide.setAttribute("x1", g.X(i)); g.guide.setAttribute("x2", g.X(i)); g.guide.setAttribute("visibility", "visible"); });
    const r = rows.at(i), tip = $("ts-tip");
    tip.textContent = "";
    tip.appendChild(el("b", null, `Issued ${fmtDate(r[H.date], { year: true })}`));
    const outcome = r[H.y] == null ? "not known (not imaged)" : (r[H.y] ? "above the flood line" : "below the flood line");
    [`Water: ${fmtWater(r[H.water])}${r[H.age] ? ` (last seen ${r[H.age]} days earlier)` : ""}`,
      `Rain, 36 days: ${r[H.rain] == null ? "–" : Math.round(r[H.rain]) + " mm"}`,
      `Forecast made then: ${fmtPct(r[H.p])}`, `Two windows later: ${outcome}`].forEach((line) => tip.appendChild(el("div", null, line)));
    tip.hidden = false;
    const x = Math.min(ev.clientX + 16, window.innerWidth - tip.offsetWidth - 8);
    tip.style.left = `${x}px`;
    tip.style.top = `${Math.max(8, ev.clientY - tip.offsetHeight - 12)}px`;
  }

  function overlay(f, rows) {
    const r = svgEl("rect", { x: f.pad.l, y: f.pad.t, width: f.W - f.pad.l - f.pad.r, height: f.h - f.pad.t - f.pad.b, fill: "transparent" }, f.svg);
    r.addEventListener("mousemove", (ev) => {
      const box = f.svg.getBoundingClientRect(), scale = f.W / box.width;
      const i = Math.max(0, Math.min(f.n - 1, Math.floor(((ev.clientX - box.left) * scale - f.pad.l) / f.step)));
      hoverAt(i, rows, ev);
    });
    r.addEventListener("mouseleave", () => { $("ts-tip").hidden = true; guides.forEach((g) => g.guide.setAttribute("visibility", "hidden")); });
  }

  function linePath(rows, col, X, Y, scale) {
    let d = "", pen = false;
    rows.forEach((r, i) => {
      const v = r[col];
      if (v == null) { pen = false; return; }
      d += `${pen ? "L" : "M"}${X(i).toFixed(1)} ${Y(v * scale).toFixed(1)}`;
      pen = true;
    });
    return d;
  }

  function drawSeries() {
    const hist = histCache[explainCode];
    if (!hist) return;
    guides = [];
    const rows = rangeN ? hist.rows.slice(-rangeN) : hist.rows;
    const thr = hist.flood_threshold_water_fraction;
    const accent = css("--accent"), muted = css("--muted"), ink2 = css("--ink-2");

    // 1. water level vs the county flood line
    const wMax = 100 * Math.max(thr * 1.6, ...rows.map((r) => r[H.water] || 0)) * 1.08;
    const a = frame($("ts-water"), rows, "Surface water seen by the radar (% of floodable land); dashed = this county's flood line", wMax,
      (v) => `${v < 1 ? v.toFixed(2) : v.toFixed(1)}%`, 190);
    svgEl("line", { x1: a.pad.l, x2: a.W - a.pad.r, y1: a.Y(100 * thr), y2: a.Y(100 * thr), stroke: ink2, "stroke-dasharray": "5 4", "stroke-width": 1.25 }, a.svg);
    const tl = svgEl("text", { x: a.W - a.pad.r, y: a.Y(100 * thr) - 5, "text-anchor": "end", fill: ink2, "font-size": 11 }, a.svg);
    tl.textContent = `flood line ${fmtWater(thr)}`;
    rows.forEach((r, i) => { if (r[H.water] == null) svgEl("rect", { x: a.X(i) - a.step / 2, y: a.h - a.pad.b - 4, width: Math.max(1, a.step - 0.5), height: 4, fill: css("--hairline") }, a.svg); });
    svgEl("path", { d: linePath(rows, H.water, a.X, a.Y, 100), fill: "none", stroke: accent, "stroke-width": 2, "stroke-linejoin": "round" }, a.svg);
    const last = rows.at(-1);
    if (last[H.water] != null) svgEl("circle", { cx: a.X(rows.length - 1), cy: a.Y(100 * last[H.water]), r: 4.5, fill: accent, stroke: css("--surface"), "stroke-width": 2 }, a.svg);
    overlay(a, rows);

    // 2. rainfall
    const rMax = Math.max(50, ...rows.map((r) => r[H.rain] || 0)) * 1.08;
    const b = frame($("ts-rain"), rows, "Rainfall in the previous 36 days (mm, CHIRPS)", rMax, (v) => `${Math.round(v)}`, 130);
    rows.forEach((r, i) => {
      if (r[H.rain] == null) return;
      svgEl("rect", { x: b.X(i) - b.step * 0.4, y: b.Y(r[H.rain]), width: Math.max(1, b.step * 0.8), height: b.h - b.pad.b - b.Y(r[H.rain]), fill: muted, "fill-opacity": 0.7 }, b.svg);
    });
    overlay(b, rows);

    // 3. forecast made at the time + what happened
    const c = frame($("ts-forecast"), rows, "Forecast made at each date (%). Top strip: red = was flooded two windows later, grey = was not", 100, (v) => `${Math.round(v)}%`, 190);
    const tY = c.Y(100 * hist.decision_threshold);
    svgEl("line", { x1: c.pad.l, x2: c.W - c.pad.r, y1: tY, y2: tY, stroke: ink2, "stroke-dasharray": "5 4", "stroke-width": 1.25 }, c.svg);
    const at = svgEl("text", { x: c.W - c.pad.r, y: tY - 5, "text-anchor": "end", fill: ink2, "font-size": 11 }, c.svg);
    at.textContent = `alert threshold ${pct(hist.decision_threshold)}`;
    svgEl("path", { d: linePath(rows, H.p, c.X, c.Y, 100), fill: "none", stroke: accent, "stroke-width": 2, "stroke-linejoin": "round" }, c.svg);
    rows.forEach((r, i) => {
      if (r[H.y] == null) return;
      svgEl("rect", { x: c.X(i) - c.step / 2, y: c.pad.t - 6, width: Math.max(1, c.step - 0.5), height: 5,
        fill: r[H.y] ? css("--critical") : css("--hairline") }, c.svg);
    });
    if (last[H.p] != null) svgEl("circle", { cx: c.X(rows.length - 1), cy: c.Y(100 * last[H.p]), r: 4.5, fill: accent, stroke: css("--surface"), "stroke-width": 2 }, c.svg);
    overlay(c, rows);

    // 4. the last ten passes, newest first
    const tb = document.querySelector("#explain-stream tbody");
    tb.textContent = "";
    hist.rows.slice(-10).reverse().forEach((r, k) => {
      const tr = el("tr", k === 0 ? "latest" : "");
      const outcome = r[H.y] == null ? "not known" : (r[H.y] ? "above flood line" : "below flood line");
      [fmtDate(r[H.date], { year: true }), fmtWater(r[H.water]), r[H.age] == null ? "–" : `${r[H.age]} d`,
        r[H.rain] == null ? "–" : `${Math.round(r[H.rain])} mm`, fmtPct(r[H.p]), outcome].forEach((txt) => tr.appendChild(el("td", null, txt)));
      tb.appendChild(tr);
    });
  }

  function loadExplain(code) {
    if (!code || code === explainCode) return;
    explainCode = code;
    $("explain-county").value = code;
    $("explain-verdict").textContent = "Loading…";
    const h = histCache[code] ? Promise.resolve(histCache[code]) : getJSON(`/history/${code}`).then((x) => (histCache[code] = x));
    Promise.all([getJSON(`/explain/${code}`), h]).then(([e]) => {
      if (code !== explainCode) return;
      explainData = e;
      renderExplain(e);
      drawSeries();
    }).catch((err) => { $("explain-verdict").textContent = "Could not load this county's explanation."; console.error(err); });
  }

  function setupExplain(forecasts) {
    const sel = $("explain-county");
    [...forecasts].sort((p, q) => p.county.localeCompare(q.county)).forEach((f) => sel.appendChild(new Option(`${f.county} (${f.state})`, f.county_pcode)));
    sel.addEventListener("change", () => { loadExplain(sel.value); });
    document.querySelectorAll(".range-toggle button").forEach((b) => b.addEventListener("click", () => {
      document.querySelectorAll(".range-toggle button").forEach((x) => x.classList.toggle("active", x === b));
      rangeN = Number(b.dataset.range);
      drawSeries();
    }));
    let t;
    addEventListener("resize", () => { clearTimeout(t); t = setTimeout(drawSeries, 150); });
    loadExplain(forecasts[0].county_pcode);
  }

  /* ---------- boot ---------- */
  Promise.all([getJSON("/forecast/latest"), getJSON("/model"), getJSON("/static/data/counties.geojson")])
    .then(([fc, card, geo]) => {
      threshold = card.decision_threshold;
      bins = makeBins(threshold);
      $("f-threshold").textContent = pct(threshold);
      fc.forecasts.forEach((f) => { byCode[f.county_pcode] = f; });
      hero(fc);
      drawMap(geo);
      legend();
      [...new Set(fc.forecasts.map((f) => f.state))].sort().forEach((s) => $("state").appendChild(new Option(s, s)));
      $("state").addEventListener("change", () => {
        drawList(fc.forecasts);
        Object.keys(layersByCode).forEach((c) => layersByCode[c].setStyle(styleFor(c)));
        const st = $("state").value;
        if (st) {
          const b = L.latLngBounds([]);
          fc.forecasts.filter((f) => f.state === st).forEach((f) => layersByCode[f.county_pcode] && b.extend(layersByCode[f.county_pcode].getBounds()));
          if (b.isValid()) map.flyToBounds(b, { padding: [20, 20], duration: 0.6 });
        } else map.flyToBounds(layer.getBounds(), { padding: [8, 8], duration: 0.6 });
      });
      drawList(fc.forecasts);
      scores(card);
      setupExplain(fc.forecasts);
    })
    .catch((err) => {
      $("hero-lede").textContent = "The forecast could not be loaded. Please try again in a moment.";
      console.error(err);
    });

  getJSON("/static/img/credits.json").then(photos).catch(() => {});
})();
