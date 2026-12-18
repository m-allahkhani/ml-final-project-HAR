/* HAR accelerometer dashboard: client-side only (Plotly.js is inlined into the page, no CDN). */
(function () {
  "use strict";

  const D = JSON.parse(document.getElementById("dash-data").textContent);
  const A = D.meta.activities;
  const USERS = D.meta.users;
  const PARTS = ["train", "validation", "test"];
  const MODELS = Object.keys(D.models);

  const BUTTER = "#FFE9B7", SKY = "#CAE1E9", BLUSH = "#FFD8E5";
  const THEMES = {
    Light: {
      scheme: "light", bg: "#FFFAF2", side: SKY, surface: "#FFFFFF", input: "#FFFFFF",
      text: "#3A3550", muted: "#7A7490", line: "#EAD9E0", shadow: "rgba(120,90,130,.10)",
      accent: BLUSH, "accent-soft": "#FFEBF2", zebra: "#FFF8EC", "on-accent": "#3A3550",
      hero: `linear-gradient(120deg, ${BUTTER} 0%, ${BLUSH} 52%, ${SKY} 100%)`,
      plot: "#FFFFFF", grid: "#F1E6EB",
      x: "#E0568A", y: "#E8A12E", z: "#4A9CC0", bar: "#E0568A",
      cycle: ["#E0568A", "#4A9CC0", "#E8A12E", "#8E7CC3", "#4FB391", "#F28B6B", "#6C8EBF", "#C06C9C", "#9AA84B", "#7F7F95"],
      heat: [[0, "#FFFFFF"], [1, "#E0568A"]],
    },
    Dark: {
      scheme: "dark", bg: "#12141B", side: "#171A23", surface: "#1B1F2A", input: "#232837",
      text: "#EDEFF5", muted: "#9AA2B7", line: "#2C3243", shadow: "rgba(0,0,0,.45)",
      accent: "#FFB8D1", "accent-soft": "#262B3B", zebra: "#202533", "on-accent": "#1B1F2A",
      hero: "linear-gradient(135deg, #222839 0%, #1B1F2A 100%)",
      plot: "#1B1F2A", grid: "#2A3042",
      x: "#FF9EC2", y: "#FFD98A", z: "#8FD3EA", bar: "#FF9EC2",
      cycle: ["#FF9EC2", "#8FD3EA", "#FFD98A", "#C3B1F2", "#9BE3C3", "#FFB596", "#A9C8F5", "#F0A8DA", "#D3E39A", "#C3C7D6"],
      heat: [[0, "#1B1F2A"], [1, "#FF9EC2"]],
    },
  };
  let themeName = "Light";
  try { const s = localStorage.getItem("har-theme"); if (THEMES[s]) themeName = s; } catch (e) { /* storage may be blocked */ }
  let T = THEMES[themeName];
  const axisColor = (k) => ({ X: T.x, Y: T.y, Z: T.z })[k];
  const actColor = (a) => T.cycle[Math.max(0, A.indexOf(a)) % T.cycle.length];

  const CONFIG = { responsive: true, displaylogo: false };
  // Chart size: every requested height is multiplied by HEIGHT_SCALE and never goes below MIN_HEIGHT (px).
  const HEIGHT_SCALE = 1.3, MIN_HEIGHT = 480;
  const FONT = '"Segoe UI", Tahoma, Vazirmatn, system-ui, sans-serif';

  // ---------------------------------------------------------------- utils ----
  const f1 = (v) => (v == null ? "-" : Number(v).toFixed(1));
  const f2 = (v) => (v == null ? "-" : Number(v).toFixed(2));
  const f3 = (v) => (v == null ? "-" : Number(v).toFixed(3));
  const int = (v) => Number(v).toLocaleString("en-US");
  const pct = (v) => (100 * v).toFixed(1) + "%";
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const range = (n) => Array.from({ length: n }, (_, i) => i);

  function h(tag, props, ...kids) {
    const e = document.createElement(tag);
    if (props) for (const k in props) {
      const v = props[k];
      if (v === false || v == null) continue;
      if (k === "class") e.className = v;
      else if (k === "html") e.innerHTML = v;
      else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
      else e.setAttribute(k, v === true ? "" : v);
    }
    for (const c of kids.flat()) if (c != null) e.append(c.nodeType ? c : document.createTextNode(c));
    return e;
  }

  function merge(a, b) {
    const out = Array.isArray(a) ? a.slice() : Object.assign({}, a);
    for (const k in b) {
      const v = b[k];
      out[k] = v && typeof v === "object" && !Array.isArray(v) && a && typeof a[k] === "object" && a[k] && !Array.isArray(a[k])
        ? merge(a[k], v) : v;
    }
    return out;
  }

  function usersWith(act) { return USERS.filter((u) => D.signals[u] && D.signals[u][act]); }
  function sig(user, act) { return D.signals[user] && D.signals[user][act]; }
  function series(g, k) {
    const flat = g.data[k], n = flat.length / 3, dur = g.dur[k];
    const t = range(n).map((i) => (n > 1 ? (dur * i) / (n - 1) : 0));
    return { t, x: range(n).map((i) => flat[3 * i]), y: range(n).map((i) => flat[3 * i + 1]), z: range(n).map((i) => flat[3 * i + 2]) };
  }

  // [windows, x(mean,std,min,max), y(...), z(...), mag mean, mag std] for one window of interleaved xyz
  function summarizeFlat(flat) {
    const n = flat.length / 3, out = [1];
    for (let j = 0; j < 3; j++) {
      let s = 0, mn = Infinity, mx = -Infinity;
      for (let i = 0; i < n; i++) { const v = flat[3 * i + j]; s += v; mn = Math.min(mn, v); mx = Math.max(mx, v); }
      const m = s / n; let q = 0;
      for (let i = 0; i < n; i++) q += (flat[3 * i + j] - m) ** 2;
      out.push(m, Math.sqrt(q / n), mn, mx);
    }
    let sm = 0; const mag = [];
    for (let i = 0; i < n; i++) { const v = Math.hypot(flat[3 * i], flat[3 * i + 1], flat[3 * i + 2]); mag.push(v); sm += v; }
    const mm = sm / n; let q = 0; mag.forEach((v) => { q += (v - mm) ** 2; });
    out.push(mm, Math.sqrt(q / n));
    return out;
  }

  const statCols = D.stat_cols;                       // ["windows","x_mean",...]
  const statIndex = {};
  D.stats.forEach((r) => { (statIndex[r[0]] = statIndex[r[0]] || {})[r[1]] = r.slice(2); });

  // ------------------------------------------------------------- plotting ----
  function baseLayout(height, top) {
    const grid = { gridcolor: T.grid, zerolinecolor: T.grid, linecolor: T.line, tickfont: { color: T.muted }, automargin: true };
    return {
      height, margin: { l: 65, r: 20, t: top == null ? 60 : top, b: 70 },
      paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: T.plot,
      font: { color: T.text, size: 14, family: FONT },
      title: { x: 0.01, xanchor: "left", font: { size: 19, color: T.text } },
      legend: { orientation: "h", yanchor: "bottom", y: 1.02, xanchor: "right", x: 1, font: { color: T.text } },
      hovermode: "x unified",
      hoverlabel: { bgcolor: T.surface, font: { color: T.text }, bordercolor: T.line },
      xaxis: Object.assign({}, grid), yaxis: Object.assign({}, grid), _grid: grid,
    };
  }

  function draw(id, data, layout, height, top) {
    const div = document.getElementById(id);
    if (!div) return;
    // Fix the container height too: otherwise Plotly's responsive resize shrinks the chart to the card's min-height.
    const H = Math.max(Math.round((height || 420) * HEIGHT_SCALE), MIN_HEIGHT);
    div.style.height = H + "px";
    const base = baseLayout(H, top);
    const grid = base._grid; delete base._grid;
    const lay = merge(base, layout || {});
    Object.keys(lay).forEach((k) => {
      if (/^(x|y)axis\d*$/.test(k)) lay[k] = merge(grid, lay[k]);
    });
    if (lay.annotations) lay.annotations.forEach((a) => { a.font = Object.assign({ color: T.text, size: 15 }, a.font || {}); });
    Plotly.react(div, data, lay, CONFIG);
  }

  function chartBox(id, extraClass) { return h("div", { class: "chart " + (extraClass || ""), id }); }

  // grid of small multiples; returns axis layout + annotations
  function gridSpec(titles, cols, hs, vs, xTitle, yTitle, sameY) {
    const n = titles.length, rows = Math.ceil(n / cols);
    const cw = (1 - (cols - 1) * hs) / cols, rh = (1 - (rows - 1) * vs) / rows;
    const layout = { annotations: [] };
    for (let i = 0; i < n; i++) {
      const r = Math.floor(i / cols), c = i % cols;
      const x0 = c * (cw + hs), y1 = 1 - r * (rh + vs), y0 = y1 - rh;
      const sfx = i === 0 ? "" : String(i + 1);
      const lastInCol = i + cols >= n;
      layout["xaxis" + sfx] = { domain: [x0, x0 + cw], anchor: "y" + sfx, title: lastInCol && xTitle ? { text: xTitle } : undefined };
      layout["yaxis" + sfx] = { domain: [y0, y1], anchor: "x" + sfx, title: c === 0 && yTitle ? { text: yTitle } : undefined };
      if (sameY && i > 0) layout["yaxis" + sfx].matches = "y";
      layout.annotations.push({ text: titles[i], x: x0 + cw / 2, y: y1, xref: "paper", yref: "paper", xanchor: "center", yanchor: "bottom", showarrow: false });
    }
    return { layout, rows };
  }
  const axName = (i, k) => (i === 0 ? k : k + (i + 1));  // "x", "x2" ...

  // --------------------------------------------------------------- tables ----
  function statsTable(rows, firstCol, showWindows) {
    const groups = [["X", ["mean", "std", "min", "max"], T.x], ["Y", ["mean", "std", "min", "max"], T.y],
      ["Z", ["mean", "std", "min", "max"], T.z], ["Magnitude", ["mean", "std"], T.cycle[3]]];
    let head1 = `<th rowspan="2" class="rl">${esc(firstCol)}</th>`;
    if (showWindows) head1 += '<th rowspan="2">Windows</th>';
    let head2 = "";
    groups.forEach(([name, subs, color]) => {
      head1 += `<th colspan="${subs.length}" class="grp gs" style="--c:${color}">${name}</th>`;
      head2 += subs.map((s, i) => `<th${i === 0 ? ' class="gs"' : ""}>${s}</th>`).join("");
    });
    let body = "";
    rows.forEach(({ label, s }) => {
      let cells = `<th class="rl">${esc(label)}</th>`;
      if (showWindows) cells += `<td>${int(s[0])}</td>`;
      let p = 1;
      groups.forEach(([, subs]) => subs.forEach((_, i) => { cells += `<td${i === 0 ? ' class="gs"' : ""}>${f2(s[p++])}</td>`; }));
      body += `<tr>${cells}</tr>`;
    });
    return h("div", { class: "pt-wrap", html: `<table class="pt"><thead><tr>${head1}</tr><tr>${head2}</tr></thead><tbody>${body}</tbody></table>` });
  }

  function simpleTable(cols, rows, opts) {
    // cols: header strings; rows: [{label, cells:[str|{v,cls}], cls}]
    opts = opts || {};
    const head = `<th class="rl">${esc(opts.first || "")}</th>` + cols.map((c) => `<th>${esc(c)}</th>`).join("");
    const body = rows.map((r) => {
      const tds = r.cells.map((c) => (c && typeof c === "object" ? `<td class="${c.cls || ""}">${c.v}</td>` : `<td>${c}</td>`)).join("");
      return `<tr class="${r.cls || ""}"><th class="rl">${esc(r.label)}</th>${tds}</tr>`;
    }).join("");
    return h("div", { class: "pt-wrap", html: `<table class="pt"><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>` });
  }

  // ------------------------------------------------------------- controls ----
  function selectCtl(label, options, value, onChange, cls) {
    const s = h("select");
    const set = (opts, val) => {
      s.innerHTML = "";
      opts.forEach((o) => { const v = typeof o === "object" ? o.value : o, t = typeof o === "object" ? o.text : o; s.append(h("option", { value: v, selected: String(v) === String(val) }, t)); });
      if (val != null) s.value = String(val);
    };
    set(options, value);
    s.addEventListener("change", () => onChange(s.value));
    return { wrap: h("label", { class: "ctl " + (cls || "") }, h("span", {}, label), s), el: s, set };
  }

  function chipsCtl(label, options, selected, onChange) {
    const box = h("div", { class: "chips" });
    let opts = options.slice(), sel = new Set(selected);
    const render = () => {
      box.innerHTML = "";
      opts.forEach((o) => {
        const cb = h("input", { type: "checkbox", checked: sel.has(o) });
        const chip = h("label", { class: "chip" + (sel.has(o) ? " on" : "") }, cb, h("span", {}, String(o)));
        cb.addEventListener("change", () => { cb.checked ? sel.add(o) : sel.delete(o); render(); onChange([...sel]); });
        box.append(chip);
      });
      box.append(h("button", { class: "btn", type: "button", onclick: () => { sel = new Set(opts); render(); onChange([...sel]); } }, "All"),
        h("button", { class: "btn", type: "button", onclick: () => { sel = new Set(); render(); onChange([]); } }, "None"));
    };
    render();
    return {
      wrap: h("div", { class: "ctl wide" }, h("span", {}, label), box),
      set(newOpts, newSel) { opts = newOpts.slice(); sel = new Set(newSel); render(); },
      get: () => opts.filter((o) => sel.has(o)),
    };
  }

  function segCtl(label, options, value, onChange) {
    const wrap = h("div", { class: "seg" });
    const render = (val) => { wrap.innerHTML = ""; options.forEach((o) => wrap.append(h("button", { type: "button", class: o === val ? "on" : "", onclick: () => { render(o); onChange(o); } }, o))); };
    render(value);
    return label ? h("div", { class: "ctl" }, h("span", {}, label), wrap) : wrap;
  }

  // ----------------------------------------------------------------- tabs ----
  const tabs = {};
  const tabOrder = [["overview", "Overview"], ["explorer", "Signal explorer"], ["acts", "Compare activities"],
    ["subjects", "Compare participants"], ["stats", "Statistics"], ["models", "Baseline models"]];

  // ------------- 1. overview
  tabs.overview = {
    build(root) {
      const m = D.meta;
      const dropped = m.n_nan_windows_dropped
        ? ` ${int(m.n_nan_windows_dropped)} windows containing NaN were removed (${int(m.n_windows_before_nan_drop)} → ${int(m.n_windows)}).` : "";
      root.append(
        h("div", { class: "note" }, `${int(D.overview.n_records)} raw records, window size ${m.window_size} samples, step ${m.step_size}.${dropped} Split source: ${D.split.source}.`),
        h("h3", {}, "Raw data"),
        h("div", { class: "grid2" }, chartBox("ov-rec-act"), chartBox("ov-win-act")),
        chartBox("ov-rec-user"),
        h("h3", {}, "Participant-level train / validation / test split"),
        h("div", { class: "grid2" }, chartBox("ov-split-people"), chartBox("ov-split-act")),
        h("div", { id: "ov-split-table" }),
      );
    },
    draw() {
      const cnt = (o) => A.map((a) => o[a]);
      draw("ov-rec-act", [{ type: "bar", x: A, y: cnt(D.overview.records_per_activity), marker: { color: A.map(actColor) },
        text: cnt(D.overview.records_per_activity).map(int), textposition: "outside", cliponaxis: false, hovertemplate: "%{x}: %{y:,}<extra></extra>" }],
        { title: { text: "Records per activity" }, yaxis: { title: { text: "Records" } }, hovermode: "closest" }, 420);
      draw("ov-win-act", [{ type: "bar", x: A, y: cnt(D.overview.windows_per_activity), marker: { color: A.map(actColor) },
        text: cnt(D.overview.windows_per_activity).map(int), textposition: "outside", cliponaxis: false, hovertemplate: "%{x}: %{y:,}<extra></extra>" }],
        { title: { text: `Windows per activity (size ${D.meta.window_size}, step ${D.meta.step_size})` }, yaxis: { title: { text: "Windows" } }, hovermode: "closest" }, 420);
      const ru = D.overview.records_per_user, us = Object.keys(ru).sort((a, b) => Number(a) - Number(b));
      draw("ov-rec-user", [{ type: "bar", x: us, y: us.map((u) => ru[u]), marker: { color: T.bar }, hovertemplate: "participant %{x}: %{y:,}<extra></extra>" }],
        { title: { text: "Records per participant" }, xaxis: { title: { text: "Participant" }, type: "category", tickangle: -90 }, yaxis: { title: { text: "Records" } }, hovermode: "closest" }, 420);

      const colors = ["#2F4B7C", "#F2A65A", "#6BAA75"];
      const np = PARTS.map((p) => D.split.participants[p].length), tot = np.reduce((s, v) => s + v, 0);
      draw("ov-split-people", [{ type: "bar", x: PARTS, y: np, marker: { color: colors }, text: np.map((v) => `${v} (${(100 * v / tot).toFixed(1)}%)`), textposition: "outside", cliponaxis: false }],
        { title: { text: `Participants per partition (total ${tot})` }, yaxis: { title: { text: "Participants" }, range: [0, Math.max(...np) * 1.25] }, hovermode: "closest" }, 420);
      const share = (p, a) => { const t = A.reduce((s, b) => s + D.split.activity_windows[p][b], 0); return t ? (100 * D.split.activity_windows[p][a] / t) : 0; };
      draw("ov-split-act", PARTS.map((p, i) => ({ type: "bar", name: p, x: A, y: A.map((a) => share(p, a)), marker: { color: colors[i] }, hovertemplate: "%{x}: %{y:.1f}%<extra>" + p + "</extra>" })),
        { title: { text: "Activity distribution per partition" }, barmode: "group", yaxis: { title: { text: "% of windows in partition" } } }, 420);

      const rows = PARTS.map((p) => ({ label: p, cells: [D.split.participants[p].length, int(D.split.windows[p]), pct(D.split.windows[p] / D.meta.n_windows),
        ...A.map((a) => int(D.split.activity_windows[p][a]))] }));
      const holder = document.getElementById("ov-split-table"); holder.innerHTML = "";
      holder.append(simpleTable(["Participants", "Windows", "% windows", ...A], rows, { first: "Partition" }));
    },
  };

  // ------------- 2. signal explorer
  tabs.explorer = {
    st: { act: A[0], user: null, k: 0 },
    build(root) {
      const st = this.st, self = this;
      st.act = A.includes("Walking") ? "Walking" : A[0];
      st.user = usersWith(st.act)[0];
      this.actSel = selectCtl("Activity", A, st.act, (v) => { st.act = v; const us = usersWith(v); if (!us.includes(st.user)) st.user = us[0]; self.userSel.set(us, st.user); st.k = 0; self.draw(); });
      this.userSel = selectCtl("Participant", usersWith(st.act), st.user, (v) => { st.user = v; st.k = 0; self.draw(); });
      this.slider = h("input", { type: "range", min: 0, max: 0, step: 1, value: 0 });
      this.slider.addEventListener("input", () => { st.k = Number(this.slider.value); self.draw(); });
      this.sliderLabel = h("span", {}, "Window");
      this.info = h("div", { class: "muted" });
      root.append(h("div", { class: "ctls" }, this.actSel.wrap, this.userSel.wrap, h("label", { class: "ctl wide" }, this.sliderLabel, this.slider)),
        this.info, chartBox("ex-chart"), h("h3", {}, "Summary of this window"), h("div", { id: "ex-table" }));
    },
    draw() {
      const st = this.st, g = sig(st.user, st.act);
      if (!g) return;
      st.k = Math.min(st.k, g.win.length - 1);
      this.slider.max = g.win.length - 1; this.slider.value = st.k; this.slider.disabled = g.win.length < 2;
      this.sliderLabel.textContent = `Window ${g.win[st.k]} of ${g.n}  (${st.k + 1}/${g.win.length} available to browse)`;
      this.info.textContent = `${g.n} windows for this participant and activity; ${g.win.length} evenly spaced ones are embedded in this page.`;
      const s = series(g, st.k);
      draw("ex-chart", ["X", "Y", "Z"].map((a) => ({ type: "scatter", mode: "lines", name: a, x: s.t, y: s[a.toLowerCase()], line: { color: axisColor(a), width: 2.6 } })),
        { title: { text: `${st.act} - participant ${st.user} - window ${g.win[st.k]}/${g.n}` }, xaxis: { title: { text: "Time (s)" } }, yaxis: { title: { text: "Acceleration" } } }, 560);
      const holder = document.getElementById("ex-table"); holder.innerHTML = "";
      holder.append(statsTable([{ label: `${st.act} (window ${g.win[st.k]})`, s: summarizeFlat(g.data[st.k]) }], "Selection", false));
    },
  };

  // ------------- 3. compare activities
  tabs.acts = {
    st: { user: null, chosen: A.slice(), layout: "Grid (one panel per activity)", scale: "Same for all panels", axis: "X" },
    build(root) {
      const st = this.st, self = this, redraw = () => self.draw();
      st.user = USERS[0];
      this.userSel = selectCtl("Participant", USERS, st.user, (v) => { st.user = v; redraw(); });
      this.chips = chipsCtl("Activities", A, st.chosen, (v) => { st.chosen = v; redraw(); });
      this.layoutSel = selectCtl("Layout", ["Grid (one panel per activity)", "Overlay (one axis)"], st.layout, (v) => { st.layout = v; self.toggle(); redraw(); });
      this.scaleSel = selectCtl("Y-axis scale", ["Same for all panels", "Independent per panel"], st.scale, (v) => { st.scale = v; redraw(); });
      this.axisSel = selectCtl("Axis", ["X", "Y", "Z"], st.axis, (v) => { st.axis = v; redraw(); });
      this.warn = h("div", { class: "warn", hidden: true });
      root.append(h("div", { class: "ctls" }, this.userSel.wrap, this.chips.wrap), h("div", { class: "ctls" }, this.layoutSel.wrap, this.scaleSel.wrap, this.axisSel.wrap),
        this.warn, chartBox("ac-chart"));
      this.toggle();
    },
    toggle() { const grid = this.st.layout.startsWith("Grid"); this.scaleSel.wrap.hidden = !grid; this.axisSel.wrap.hidden = grid; },
    draw() {
      const st = this.st;
      const avail = st.chosen.filter((a) => sig(st.user, a));
      const missing = st.chosen.filter((a) => !avail.includes(a));
      this.warn.hidden = !missing.length;
      this.warn.textContent = missing.length ? `Participant ${st.user} has no ${D.meta.window_size}-sample window for: ${missing.join(", ")}` : "";
      if (!avail.length) { Plotly.purge(document.getElementById("ac-chart")); return; }
      const first = (a) => series(sig(st.user, a), 0);
      if (st.layout.startsWith("Grid")) {
        const n = avail.length, cols = n <= 3 ? n : n === 4 ? 2 : 3;
        const gs = gridSpec(avail, cols, 0.04, 0.14, "Time (s)", "Acceleration", st.scale.startsWith("Same"));
        const traces = [];
        avail.forEach((a, i) => {
          const s = first(a);
          ["X", "Y", "Z"].forEach((ax) => traces.push({ type: "scatter", mode: "lines", name: ax, legendgroup: ax, showlegend: i === 0, x: s.t, y: s[ax.toLowerCase()],
            xaxis: axName(i, "x"), yaxis: axName(i, "y"), line: { color: axisColor(ax), width: 2.4 } }));
        });
        draw("ac-chart", traces, Object.assign({ title: { text: `Participant ${st.user}: all selected activities` }, hovermode: "x" }, gs.layout),
          gs.rows <= 2 ? 560 : Math.round((560 * gs.rows) / 2), 100);
      } else {
        const key = st.axis.toLowerCase();
        draw("ac-chart", avail.map((a) => { const s = first(a); return { type: "scatter", mode: "lines", name: a, x: s.t, y: s[key], line: { color: actColor(a), width: 2.6 } }; }),
          { title: { text: `Axis ${st.axis} - participant ${st.user}` }, xaxis: { title: { text: "Time (s)" } }, yaxis: { title: { text: "Acceleration" } } }, 560);
      }
    },
  };

  // ------------- 4. compare participants
  tabs.subjects = {
    st: { act: A[0], sel: [] },
    build(root) {
      const st = this.st, self = this;
      st.act = A.includes("Walking") ? "Walking" : A[0];
      const opts = usersWith(st.act); st.sel = opts.slice(0, 4);
      this.actSel = selectCtl("Activity", A, st.act, (v) => { st.act = v; const o = usersWith(v); st.sel = o.slice(0, 4); self.chips.set(o, st.sel); self.draw(); });
      this.chips = chipsCtl("Participants", opts, st.sel, (v) => { st.sel = v; self.draw(); });
      root.append(h("div", { class: "ctls" }, this.actSel.wrap, this.chips.wrap),
        h("div", { class: "muted" }, "The first window of each participant is shown."), chartBox("sb-chart"),
        h("div", { id: "sb-info" }));
    },
    draw() {
      const st = this.st, sel = USERS.filter((u) => st.sel.includes(u) && sig(u, st.act));
      const info = document.getElementById("sb-info"); info.innerHTML = "";
      if (!sel.length) { Plotly.purge(document.getElementById("sb-chart")); info.append(h("div", { class: "note" }, "Select at least one participant.")); return; }
      const gs = gridSpec(["X axis", "Y axis", "Z axis"], 3, 0.05, 0.14, "Time (s)", "Acceleration", false);
      const traces = [];
      sel.forEach((u, i) => {
        const s = series(sig(u, st.act), 0);
        ["x", "y", "z"].forEach((k, j) => traces.push({ type: "scatter", mode: "lines", name: `Participant ${u}`, legendgroup: u, showlegend: j === 0, x: s.t, y: s[k],
          xaxis: axName(j, "x"), yaxis: axName(j, "y"), line: { color: T.cycle[i % T.cycle.length], width: 2.4 } }));
      });
      draw("sb-chart", traces, Object.assign({ title: { text: `${st.act}: same activity across participants` }, hovermode: "x" }, gs.layout), 520, 100);
    },
  };

  // ------------- 5. statistics
  tabs.stats = {
    st: { user: USERS[0], act: A[0] },
    build(root) {
      const st = this.st, self = this;
      this.userSel = selectCtl("Participant", USERS, st.user, (v) => { st.user = v; self.drawUser(); });
      this.actSel = selectCtl("Activity", A, st.act, (v) => { st.act = v; self.drawAct(); });
      const hasGravity = !!D.gravity;
      root.append(
        h("h3", {}, "Per activity (one participant)"), h("div", { class: "ctls" }, this.userSel.wrap),
        h("div", { id: "st-user-table" }), chartBox("st-user-bar"),
        h("h3", {}, "Per participant (one activity)"), h("div", { class: "ctls" }, this.actSel.wrap), h("div", { id: "st-act-table" }),
        h("h3", {}, "Raw magnitude distribution and per-axis range (all raw samples)"),
        chartBox("st-box"), chartBox("st-radar"),
        h("h3", {}, "Window features by activity (mean ± std over windows)"),
        h("div", { class: "muted" }, "Highlighted cell = highest mean in that column. Rows sorted by magnitude std. Dominant frequency is in cycles per sample."),
        h("div", { id: "st-feat" }),
        hasGravity ? h("h3", {}, "Static postures: gravity direction") : null,
        hasGravity ? h("div", { class: "muted" }, "Gravity estimate = mean of each axis in the window, for the static activities (Sitting / Standing).") : null,
        hasGravity ? h("div", { id: "st-grav" }) : null,
        hasGravity ? chartBox("st-grav-chart") : null);
    },
    draw() { this.drawUser(); this.drawAct(); this.drawGlobal(); },
    drawUser() {
      const u = this.st.user, rows = A.filter((a) => statIndex[u] && statIndex[u][a]).map((a) => ({ label: a, s: statIndex[u][a] }));
      const holder = document.getElementById("st-user-table"); holder.innerHTML = "";
      if (rows.length) holder.append(statsTable(rows, "Activity", true));
      const magStd = statCols.indexOf("mag_std") - 0;      // index inside the stat row
      draw("st-user-bar", [{ type: "bar", x: rows.map((r) => r.label), y: rows.map((r) => r.s[magStd]), marker: { color: T.bar }, hovertemplate: "%{x}: %{y:.3f}<extra></extra>" }],
        { title: { text: `Signal variability (std of magnitude) by activity, participant ${u}` }, yaxis: { title: { text: "Std of magnitude" } }, hovermode: "closest" }, 380);
    },
    drawAct() {
      const a = this.st.act, rows = USERS.filter((u) => statIndex[u] && statIndex[u][a]).map((u) => ({ label: u, s: statIndex[u][a] }));
      const holder = document.getElementById("st-act-table"); holder.innerHTML = "";
      holder.append(statsTable(rows, "Participant", true));
    },
    drawGlobal() {
      const acts = A.filter((a) => D.boxes[a]).sort((a, b) => D.boxes[a].median - D.boxes[b].median);
      draw("st-box", acts.map((a) => { const b = D.boxes[a]; return { type: "box", name: a, x: [a], q1: [b.q1], median: [b.median], q3: [b.q3], lowerfence: [b.lower], upperfence: [b.upper],
        mean: [b.mean], marker: { color: actColor(a) }, line: { color: actColor(a) }, boxpoints: false, showlegend: false }; }),
        { title: { text: "Acceleration magnitude per activity (sorted by median; whiskers = 1.5 x IQR)" }, yaxis: { title: { text: "Magnitude" } }, hovermode: "closest" }, 460);

      const panels = [["min", "Min per axis"], ["max", "Max per axis"], ["range", "Range (max - min)"]];
      const lay = { title: { text: "Accelerometer per-axis extremes by activity" }, annotations: [], hovermode: "closest" };
      const traces = [];
      panels.forEach(([key, title], i) => {
        const x0 = i / 3 + 0.01, x1 = (i + 1) / 3 - 0.01, pk = "polar" + (i ? i + 1 : "");
        lay[pk] = { domain: { x: [x0, x1], y: [0, 0.88] }, bgcolor: T.plot, radialaxis: { gridcolor: T.grid, linecolor: T.line, tickfont: { color: T.muted } },
          angularaxis: { gridcolor: T.grid, linecolor: T.line, tickfont: { color: T.text } } };
        lay.annotations.push({ text: title, x: (x0 + x1) / 2, y: 0.97, xref: "paper", yref: "paper", xanchor: "center", showarrow: false });
        A.filter((a) => D.ranges[a]).forEach((a) => {
          const r = D.ranges[a][key];
          traces.push({ type: "scatterpolar", subplot: "polar" + (i ? i + 1 : ""), name: a, legendgroup: a, showlegend: i === 0, r: [...r, r[0]], theta: ["x", "y", "z", "x"],
            mode: "lines", fill: key === "range" ? "toself" : "none", opacity: 0.9, line: { color: actColor(a), width: 2 } });
        });
      });
      draw("st-radar", traces, lay, 520, 70);

      // features table
      const metrics = D.features.metrics;
      const order = A.slice().sort((a, b) => D.features.mean[b].mag_std - D.features.mean[a].mag_std);
      const best = {}; metrics.forEach((m) => { best[m.key] = order.reduce((p, a) => (D.features.mean[a][m.key] > D.features.mean[p][m.key] ? a : p), order[0]); });
      const holder = document.getElementById("st-feat"); holder.innerHTML = "";
      holder.append(simpleTable(metrics.map((m) => m.label), order.map((a) => ({ label: a,
        cells: metrics.map((m) => ({ v: `${f3(D.features.mean[a][m.key])} ± ${f3(D.features.std[a][m.key])}`, cls: best[m.key] === a ? "best" : "c" })) })), { first: "Activity" }));

      if (D.gravity) {
        const g = D.gravity, ga = g.activities, gh = document.getElementById("st-grav"); gh.innerHTML = "";
        gh.append(simpleTable(["Norm mean", "Norm std", "Norm min", "Norm max", "Mean X", "Mean Y", "Mean Z"], ga.map((a) => ({ label: a,
          cells: [g.norm[a].mean, g.norm[a].std, g.norm[a].min, g.norm[a].max, ...g.axis_mean[a]].map(f3) })), { first: "Activity" }));
        const dirs = [...new Set(ga.flatMap((a) => Object.keys(g.dominant[a])))].sort();
        draw("st-grav-chart", dirs.map((d, i) => ({ type: "bar", name: d, x: ga, y: ga.map((a) => g.dominant[a][d] || 0), marker: { color: T.cycle[i % T.cycle.length] },
          hovertemplate: "%{x}: %{y:.2f}<extra>" + d + "</extra>" })),
          { title: { text: "Dominant gravity axis per activity (fraction of windows)" }, barmode: "stack", yaxis: { title: { text: "Fraction of windows" } } }, 380);
      }
    },
  };

  // ------------- 6. baseline models
  tabs.models = {
    st: { part: "test", model: MODELS[MODELS.length - 1], norm: "Counts", metric: "f1" },
    build(root) {
      const st = this.st, self = this;
      const modelRows = [];
      this.partSel = selectCtl("Partition", PARTS, st.part, (v) => { st.part = v; self.drawDetail(); });
      this.modelSel = selectCtl("Model", MODELS, st.model, (v) => { st.model = v; self.drawDetail(); });
      this.normSeg = segCtl("Confusion matrix", ["Counts", "% of true class"], st.norm, (v) => { st.norm = v; self.drawDetail(); });
      this.metricSel = selectCtl("Per-class metric", [{ value: "f1", text: "F1-score" }, { value: "precision", text: "Precision" }, { value: "recall", text: "Recall" }], st.metric, (v) => { st.metric = v; self.drawCompare(); });
      root.append(
        h("div", { class: "note", id: "md-note" }),
        h("h3", {}, "Overall results"),
        h("div", { id: "md-summary" }),
        h("div", { class: "grid2" }, chartBox("md-acc"), chartBox("md-f1")),
        h("h3", {}, "Model details"),
        h("div", { class: "ctls" }, this.modelSel.wrap, this.partSel.wrap, this.normSeg),
        h("div", { class: "muted", id: "md-desc" }),
        h("div", { class: "grid2" }, chartBox("md-cm"), h("div", { id: "md-report" })),
        h("h3", {}, "Per-class comparison of the models"),
        h("div", { class: "ctls" }, this.metricSel.wrap),
        chartBox("md-class"),
        h("h3", {}, "Logistic regression: validation macro-F1 versus C"),
        chartBox("md-c"));
    },
    draw() { this.drawSummary(); this.drawDetail(); this.drawCompare(); this.drawC(); },
    drawSummary() {
      const cols = [];
      PARTS.forEach((p) => { cols.push(`${p} accuracy`, `${p} macro-F1`); });
      const bestOf = (key) => { const v = MODELS.map((m) => D.models[m].parts.test[key]); return Math.max(...v); };
      const rows = MODELS.map((m) => ({ label: m, cells: PARTS.flatMap((p) => ["accuracy", "macro_f1"].map((k) => {
        const val = D.models[m].parts[p][k];
        return { v: f3(val), cls: p === "test" && val === bestOf(k) && MODELS.length > 1 ? "best" : "c" };
      })) }));
      const holder = document.getElementById("md-summary"); holder.innerHTML = "";
      holder.append(simpleTable(cols, rows, { first: "Model" }));
      const note = document.getElementById("md-note");
      const lrName = MODELS.find((m) => /logistic/i.test(m)), mjName = MODELS.find((m) => /majority/i.test(m));
      if (lrName && mjName) {
        const a = D.models[mjName].parts.test, b = D.models[lrName].parts.test;
        note.textContent = `On the held-out test participants, ${mjName} reaches accuracy ${f3(a.accuracy)} / macro-F1 ${f3(a.macro_f1)}; ${lrName} reaches ${f3(b.accuracy)} / ${f3(b.macro_f1)}. Macro-F1 averages the per-class F1 scores, so it exposes classes the model never predicts, which accuracy hides.`;
      } else note.textContent = "Baseline model results (participant-level split).";

      const mk = (key, title) => draw(key === "accuracy" ? "md-acc" : "md-f1", MODELS.map((m, i) => ({ type: "bar", name: m, x: PARTS, y: PARTS.map((p) => D.models[m].parts[p][key]),
        marker: { color: T.cycle[i % T.cycle.length] }, text: PARTS.map((p) => f3(D.models[m].parts[p][key])), textposition: "outside", cliponaxis: false })),
        { title: { text: title }, barmode: "group", yaxis: { range: [0, 1.05], title: { text: key === "accuracy" ? "Accuracy" : "Macro-F1" } }, hovermode: "closest" }, 420);
      mk("accuracy", "Accuracy by partition"); mk("macro_f1", "Macro-F1 by partition");
    },
    drawDetail() {
      const st = this.st, mod = D.models[st.model], r = mod.parts[st.part];
      document.getElementById("md-desc").textContent = mod.description || "";
      const cls = D.meta.classes, pctMode = st.norm !== "Counts";
      const z = r.cm.map((row) => { const s = row.reduce((a, b) => a + b, 0) || 1; return pctMode ? row.map((v) => (100 * v) / s) : row; });
      const zmax = Math.max(...z.flat(), 1);
      const ann = [];
      z.forEach((row, i) => row.forEach((v, j) => ann.push({ x: cls[j], y: cls[i], xref: "x", yref: "y", showarrow: false,
        text: pctMode ? v.toFixed(0) + "%" : int(v), font: { color: v > zmax / 2 ? "#FFFFFF" : T.text, size: 13 } })));
      draw("md-cm", [{ type: "heatmap", z, x: cls, y: cls, colorscale: T.heat, zmin: 0, zmax: pctMode ? 100 : zmax, xgap: 2, ygap: 2,
        hovertemplate: "true %{y}, predicted %{x}: %{z:.1f}<extra></extra>", colorbar: { tickfont: { color: T.muted } } }],
        { title: { text: `${st.model}, ${st.part}${pctMode ? " (% per true class)" : ""}` }, hovermode: "closest", annotations: ann,
          xaxis: { title: { text: "Predicted" }, type: "category", side: "bottom" }, yaxis: { title: { text: "True" }, type: "category", autorange: "reversed" } }, 520);
      const rows = r.report.map((x, i) => ({ label: x.name, cls: i >= cls.length ? "avg" : "", cells: [f3(x.precision), f3(x.recall), f3(x.f1), int(x.support)] }));
      const holder = document.getElementById("md-report"); holder.innerHTML = "";
      holder.append(h("h4", { style: "margin:.4rem 0 .4rem" }, `Classification report: ${st.model}, ${st.part}`),
        simpleTable(["Precision", "Recall", "F1-score", "Support"], rows, { first: "Class" }));
    },
    drawCompare() {
      const st = this.st, cls = D.meta.classes, label = { f1: "F1-score", precision: "Precision", recall: "Recall" }[st.metric];
      draw("md-class", MODELS.map((m, i) => ({ type: "bar", name: m, x: cls, y: cls.map((c) => D.models[m].parts[st.part].report.find((x) => x.name === c)[st.metric]),
        marker: { color: T.cycle[i % T.cycle.length] }, hovertemplate: "%{x}: %{y:.3f}<extra>" + m + "</extra>" })),
        { title: { text: `${label} per class, ${st.part} set` }, barmode: "group", yaxis: { range: [0, 1.05], title: { text: label } }, hovermode: "x" }, 440);
    },
    drawC() {
      const lr = MODELS.map((m) => D.models[m]).find((m) => m.val_scores), el = document.getElementById("md-c");
      if (!lr) { el.hidden = true; return; }
      const best = lr.val_scores.reduce((p, c) => (c.macro_f1 > p.macro_f1 ? c : p), lr.val_scores[0]);
      draw("md-c", [{ type: "scatter", mode: "lines+markers", x: lr.val_scores.map((v) => v.C), y: lr.val_scores.map((v) => v.macro_f1), line: { color: T.x, width: 2.6 }, marker: { size: 9, color: T.x },
        name: "validation macro-F1", hovertemplate: "C=%{x}: %{y:.4f}<extra></extra>" },
        { type: "scatter", mode: "markers", x: [best.C], y: [best.macro_f1], marker: { size: 16, symbol: "star", color: T.y, line: { color: T.text, width: 1 } }, name: `best C = ${best.C}` }],
        { title: { text: "Choosing C on the validation participants" }, xaxis: { type: "log", title: { text: "C (inverse regularisation strength)" } }, yaxis: { title: { text: "Validation macro-F1" } }, hovermode: "closest" }, 420);
    },
  };

  // ------------------------------------------------------------ app shell ----
  const root = document.getElementById("app");
  function applyTheme() {
    Object.keys(T).forEach((k) => { if (typeof T[k] === "string" && !["scheme", "x", "y", "z", "bar"].includes(k)) root.style.setProperty("--" + k, T[k]); });
    root.style.colorScheme = T.scheme;
    document.documentElement.style.background = T.bg;
    document.body.style.background = T.bg;
  }

  const m = D.meta;
  const panels = {}, buttons = {};
  const tabBar = h("div", { class: "tabs", role: "tablist" });
  tabOrder.forEach(([id, title]) => {
    buttons[id] = h("button", { type: "button", role: "tab", onclick: () => showTab(id) }, title);
    tabBar.append(buttons[id]);
    panels[id] = h("section", { class: "panel", id: "tab-" + id, hidden: true });
    tabs[id].built = false; tabs[id].dirty = true;
  });

  const themeSeg = segCtl(null, Object.keys(THEMES), themeName, (v) => {
    themeName = v; T = THEMES[v]; try { localStorage.setItem("har-theme", v); } catch (e) { /* ignore */ }
    applyTheme(); Object.values(tabs).forEach((t) => { t.dirty = true; }); showTab(active);
  });

  let active = "overview";
  function showTab(id) {
    active = id;
    tabOrder.forEach(([k]) => { panels[k].hidden = k !== id; buttons[k].className = k === id ? "on" : ""; buttons[k].setAttribute("aria-selected", k === id); });
    const t = tabs[id];
    if (!t.built) { t.build(panels[id]); t.built = true; t.dirty = true; }
    if (t.dirty) { t.draw(); t.dirty = false; }
    else panels[id].querySelectorAll(".js-plotly-plot").forEach((d) => Plotly.Plots.resize(d));
    try { history.replaceState(null, "", "#" + id); } catch (e) { /* file:// or sandbox */ }
  }

  root.append(h("div", { class: "wrap" },
    h("div", { class: "hero" }, h("div", { class: "hero-row" },
      h("div", {}, h("h1", {}, "Accelerometer signals dashboard"),
        h("p", {}, "Explore X, Y, Z signals, compare activities and participants, and read the baseline-model results (WISDM).")),
      h("div", { class: "pills" },
        h("span", { class: "pill" }, h("i", { style: `background:${BLUSH}` }), `${m.n_participants} participants`),
        h("span", { class: "pill" }, h("i", { style: `background:${BUTTER}` }), `${m.n_activities} activities`),
        h("span", { class: "pill" }, h("i", { style: `background:${SKY}` }), `${int(m.n_windows)} windows · ${m.window_size} samples`),
        themeSeg))),
    tabBar, ...tabOrder.map(([id]) => panels[id]),
    h("div", { class: "foot" }, "Static dashboard: all data and Plotly.js are embedded in this single file; it works offline.")));

  applyTheme();
  const fromHash = (location.hash || "").replace("#", "");
  showTab(tabs[fromHash] ? fromHash : "overview");
  window.addEventListener("hashchange", () => { const k = location.hash.replace("#", ""); if (tabs[k] && k !== active) showTab(k); });
})();
