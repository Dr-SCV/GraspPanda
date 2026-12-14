/* Leaderboard page (docs/benchmarks/graspnet1b.md, tools/make_benchmark_pages.py).
 * One live list, built from the JSON of the page, replaces the static lists. It shows the
 * leaderboard of one benchmark and one collision-filter setting: a rank is assigned among
 * rows with the same setting only. Rows are keyed by method, so a row that exists in two
 * benchmarks or in both settings travels to its new rank. Every change
 * runs on springs (critically damped or nearly so, settling in 350 to 550 ms) that keep
 * their velocity when a new input retargets them mid-flight. Only transform, opacity, filter
 * and clip-path change per frame. With reduced motion every change is instant. All motion
 * reads requestAnimationFrame and performance.now(). */
(function () {
  "use strict";
  var root = document.querySelector(".lb[data-lb]");
  if (!root || !window.requestAnimationFrame) return;
  var DATA = JSON.parse(root.querySelector("script.lb-data").textContent);
  var MINUS = "−";
  var DASH = DATA.dash;
  var reduceMQ = window.matchMedia("(prefers-reduced-motion: reduce)");
  var phoneMQ = window.matchMedia("(max-width: 44.9375em)");

  /* ================================================================ springs */
  // [stiffness, damping] for a unit mass. Damping ratio 0.9 to 1: at most 1 % overshoot.
  var PRESET = {
    layout: [180, 25.5],  // rows, bands, tab line: about 480 ms to rest
    value: [200, 27],     // bars, ticks, gap segments
    digit: [300, 34],     // odometer wheels: about 330 ms to rest
    thumb: [300, 33],     // the thumbs of the segmented controls
    fade: [320, 34],      // blur-in and fade of text and rows
    exit: [700, 53]       // rows that leave: gone in about 150 ms, before the others pass
  };
  var active = [];
  var raf = 0;
  var last = 0;
  function still() { return reduceMQ.matches; }

  function Spring(owner, x, preset, rest) {
    this.o = owner; this.x = x; this.v = 0; this.t = x; this.wait = 0; this.next = x;
    this.k = PRESET[preset][0]; this.c = PRESET[preset][1]; this.rest = rest || 0.001;
  }
  Spring.prototype.to = function (t, delay) {
    if (still()) { this.set(t); this.o.kick(); return this; }
    if (delay > 0) { this.wait = delay; this.next = t; }
    else { this.wait = 0; this.t = t; }
    this.o.kick();
    return this;
  };
  Spring.prototype.set = function (x) { this.x = this.t = this.next = x; this.v = 0; this.wait = 0; return this; };
  Spring.prototype.target = function () { return this.wait > 0 ? this.next : this.t; };
  Spring.prototype.step = function (dt) {
    if (this.wait > 0) {
      this.wait -= dt;
      if (this.wait > 0) return true;
      dt = -this.wait; this.wait = 0; this.t = this.next;
    }
    if (this.x === this.t && this.v === 0) return false;
    var n = Math.max(1, Math.ceil(dt * 240)), h = dt / n;
    for (var i = 0; i < n; i++) {
      this.v += (-this.k * (this.x - this.t) - this.c * this.v) * h;
      this.x += this.v * h;
    }
    if (Math.abs(this.x - this.t) < this.rest && Math.abs(this.v) < this.rest * 10) { this.x = this.t; this.v = 0; return false; }
    return true;
  };

  function Anim(render) { this.springs = []; this.render = render; this.on = false; }
  Anim.prototype.spring = function (x, preset, rest) { var s = new Spring(this, x, preset, rest); this.springs.push(s); return s; };
  Anim.prototype.kick = function () {
    if (!this.on) { this.on = true; active.push(this); }
    if (!raf) { last = performance.now(); raf = requestAnimationFrame(frame); }
  };
  function frame(now) {
    var dt = Math.min(0.05, Math.max(0, (now - last) / 1000));
    last = now;
    var keep = [];
    for (var i = 0; i < active.length; i++) {
      var a = active[i], moving = false;
      for (var j = 0; j < a.springs.length; j++) if (a.springs[j].step(dt)) moving = true;
      a.render();
      if (moving) keep.push(a); else a.on = false;
    }
    active = keep;
    raf = active.length ? requestAnimationFrame(frame) : 0;
  }

  function el(tag, cls, html) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (html != null) e.innerHTML = html;
    return e;
  }
  function blur(px) { return px > 0.05 ? "blur(" + px.toFixed(2) + "px)" : "none"; }
  function clamp(x, a, b) { return Math.max(a, Math.min(b, x)); }
  function num(s) { return s == null || s === DASH ? null : parseFloat(String(s).replace(MINUS, "-")); }

  /* Text that arrives sharp: blur 4 px to 0, opacity, a 4 px rise. p runs 0 to 1. */
  function arrive(node, p, rise) {
    var q = clamp(p, 0, 1);
    node.style.opacity = q.toFixed(3);
    node.style.filter = still() ? "none" : blur((1 - q) * 4);
    node.style.transform = q >= 1 ? "" : "translate3d(0," + ((1 - q) * (rise == null ? 4 : rise)).toFixed(2) + "px,0)";
  }

  /* ================================================================ odometer */
  // kinds: "value" = sign, 2 integer places, point, 2 decimals; "rep" without the sign;
  // "rank" = 2 integer places.
  var KINDS = { value: { sign: true, int: 2, dec: 2 }, rep: { sign: false, int: 2, dec: 2 }, rank: { sign: false, int: 2, dec: 0 } };
  function Odo(kind) {
    var K = KINDS[kind], self = this;
    this.K = K; this.text = null;
    this.node = el("span", "lb-odo");
    this.node.setAttribute("aria-hidden", "true");
    this.anim = new Anim(function () { self.render(); });
    this.slots = [];
    var places = K.int + K.dec;
    if (K.sign) this.node.appendChild(el("span", "lb-slot lb-slot--sign"));
    for (var i = 0; i < places; i++) {
      if (i === K.int) {
        this.dot = el("span", "lb-slot lb-slot--dot", ".");
        this.dot.style.overflow = "visible";
        this.node.appendChild(this.dot);
      }
      var slot = el("span", "lb-slot"), wheel = el("span", "lb-wheel");
      for (var d = 0; d <= 10; d++) wheel.appendChild(el("b", null, String(d % 10)));
      slot.appendChild(wheel); this.node.appendChild(slot);
      this.slots.push({ slot: slot, wheel: wheel, pos: this.anim.spring(0, "digit", 0.002), vis: this.anim.spring(0, "fade", 0.002), shown: false });
    }
    if (K.dec) this.dotVis = this.anim.spring(0, "fade", 0.002);
    if (K.sign) {
      this.plus = el("span", "lb-glyph", "+"); this.minus = el("span", "lb-glyph", MINUS);
      this.node.appendChild(this.plus); this.node.appendChild(this.minus);
      this.plusVis = this.anim.spring(0, "fade", 0.002); this.minusVis = this.anim.spring(0, "fade", 0.002);
      this.signX = this.anim.spring(0, "digit", 0.002);
    }
    this.dash = el("span", "lb-dash", DASH);
    this.node.appendChild(this.dash);
    this.dashVis = this.anim.spring(0, "fade", 0.002);
  }
  Odo.prototype.parse = function (s) {
    var K = this.K, out = { sign: "", digits: [], dash: false, dot: false };
    if (s == null || s === "") { out.blank = true; for (var b = 0; b < K.int + K.dec; b++) out.digits.push(null); return out; }
    if (s === DASH) { out.dash = true; for (var c = 0; c < K.int + K.dec; c++) out.digits.push(null); return out; }
    if (s[0] === "+" || s[0] === MINUS) { out.sign = s[0]; s = s.slice(1); }
    var parts = s.split("."), ip = parts[0], fp = parts[1] || "";
    for (var i = 0; i < K.int; i++) {
      var k = ip.length - K.int + i;
      out.digits.push(k >= 0 ? +ip[k] : null);
    }
    for (var j = 0; j < K.dec; j++) out.digits.push(j < fp.length ? +fp[j] : null);
    out.dot = fp.length > 0;
    out.lead = K.int - ip.length;  // index of the first integer place in use
    return out;
  };
  // dir: +1 rolls the wheels up (new digits rise from below), -1 down. delay in seconds.
  Odo.prototype.set = function (s, dir, delay, instant) {
    if (s === this.text && !instant) return;
    var P = this.parse(s), n = 0, step = 0.015;
    delay = delay || 0;
    for (var i = 0; i < this.slots.length; i++) {
      var sl = this.slots[i], d = P.digits[i];
      if (d == null) {
        if (instant) sl.vis.set(0); else if (sl.vis.target() !== 0) sl.vis.to(0, delay + n++ * step);
        sl.shown = false;
        continue;
      }
      if (instant) { sl.pos.set(d); sl.vis.set(1); sl.shown = true; continue; }
      if (!sl.shown || sl.vis.x < 0.04) {
        // a place that appears rolls in from two digits away while it fades in
        sl.pos.set(d - (dir || 1) * 2); sl.pos.to(d, delay + n * step); sl.vis.to(1, delay + n++ * step); sl.shown = true;
        continue;
      }
      var x = sl.pos.x, cur = ((Math.round(sl.pos.target()) % 10) + 10) % 10;
      if (cur === d && sl.vis.target() === 1) continue;  // unchanged places stay still
      // the shorter way round the wheel; a tie follows the direction of the value
      var up = (((d - x) % 10) + 10) % 10, t = up > 5 || (up === 5 && (dir || 1) < 0) ? x + up - 10 : x + up;
      if (Math.abs(t - x) < 0.02) t = x;
      sl.pos.to(t, delay + n * step); sl.vis.to(1, delay + n++ * step);
    }
    var showDot = P.dot && !P.dash;
    if (this.dotVis) { if (instant) this.dotVis.set(showDot ? 1 : 0); else this.dotVis.to(showDot ? 1 : 0, delay); }
    if (this.plus) {
      var lead = P.lead == null ? 1 : P.lead, sx = lead - 1 + (this.K.sign ? 1 : 0);
      var pv = P.sign === "+" ? 1 : 0, mv = P.sign === MINUS ? 1 : 0;
      if (instant) { this.plusVis.set(pv); this.minusVis.set(mv); this.signX.set(sx); }
      else {
        this.plusVis.to(pv, delay); this.minusVis.to(mv, delay);
        if (this.plusVis.x < 0.02 && this.minusVis.x < 0.02) this.signX.set(sx); else this.signX.to(sx, delay);
      }
    }
    if (instant) this.dashVis.set(P.dash ? 1 : 0); else this.dashVis.to(P.dash ? 1 : 0, delay + 0.03);
    this.text = s;
    if (instant) this.render(); else this.anim.kick();
  };
  Odo.prototype.render = function () {
    var calm = still();
    for (var i = 0; i < this.slots.length; i++) {
      var sl = this.slots[i], p = sl.pos.x, f = ((p % 10) + 10) % 10, q = clamp(sl.vis.x, 0, 1);
      sl.wheel.style.transform = "translate3d(0," + (-f * 1.4).toFixed(4) + "em,0)";
      var b = calm ? 0 : Math.min(1.6, Math.abs(sl.pos.v) * 0.06) + (1 - q) * 3;
      sl.wheel.style.filter = blur(b);
      sl.slot.style.opacity = q.toFixed(3);
    }
    if (this.dotVis) this.dot.style.opacity = clamp(this.dotVis.x, 0, 1).toFixed(3);
    if (this.plus) {
      var tx = "translate3d(" + this.signX.x.toFixed(4) + "ch,0,0)";
      arriveGlyph(this.plus, this.plusVis.x, tx);
      arriveGlyph(this.minus, this.minusVis.x, tx);
    }
    arriveGlyph(this.dash, this.dashVis.x, "");
  };
  function arriveGlyph(node, p, tx) {
    var q = clamp(p, 0, 1);
    node.style.opacity = q.toFixed(3);
    node.style.filter = still() ? "none" : blur((1 - q) * 3);
    node.style.transform = (tx || "") + (q < 1 ? " translate3d(0," + ((1 - q) * 4).toFixed(2) + "px,0)" : "");
  }

  /* ================================================================ one value cell */
  var barWidth = 200;  // px, measured; the smallest visible difference is 1.5 px
  function Cell(focus) {
    var self = this;
    this.node = el("span", "lb-cell" + (focus ? " lb-cell--focus" : ""));
    this.node.setAttribute("role", "cell");
    var line = el("span", "lb-line");
    this.repWrap = el("span", "lb-rep");
    this.rep = new Odo("rep");
    this.repWrap.appendChild(this.rep.node);
    this.numWrap = el("span", "lb-num");
    this.num = new Odo("value");
    this.numWrap.appendChild(this.num.node);
    line.appendChild(this.repWrap); line.appendChild(this.numWrap);
    this.bar = el("span", "lb-bar");
    this.bar.setAttribute("aria-hidden", "true");
    this.fill = el("i", "lb-fill"); this.ink = el("i", "lb-fill lb-fill--ink");
    this.neg = el("i", "lb-gap lb-gap--neg"); this.pos = el("i", "lb-gap lb-gap--pos");
    this.tick = el("i", "lb-tick");
    [this.fill, this.ink, this.neg, this.pos, this.tick].forEach(function (n) { self.bar.appendChild(n); });
    this.sr = el("span", "lb-sr");
    this.node.appendChild(line); this.node.appendChild(this.bar); this.node.appendChild(this.sr);
    this.anim = new Anim(function () { self.render(); });
    var A = this.anim;
    this.mv = A.spring(0, "value", 0.002);     // measured AP
    this.rv = A.spring(0, "value", 0.002);     // reported AP (the anchor of the zoom)
    this.z = A.spring(0, "value", 0.0004);     // 0: bars span 0 to 80 AP, 1: 10 AP either side of reported
    this.g = A.spring(0, "value", 0.0004);     // how far the gap segment has grown out of the bar end
    this.fillP = A.spring(1, "fade", 0.002);   // fill opacity (0 for rows without a reported value)
    this.inkOn = A.spring(0, "fade", 0.002);   // ink fill for the ranking split
    this.rVis = A.spring(0, "fade", 0.002);    // reported tick
    this.e = A.spring(1, "fade", 0.002);       // emphasis of the number
    this.repP = A.spring(0, "fade", 0.002);    // reported value beside the difference
    this.val = null; this.zero = false;
  }
  var SPAN = DATA.span;  // AP either side of the reported value in the second state
  // v: {m, r, d} strings; mode; on: ranking split; o: {instant, delay}
  Cell.prototype.update = function (v, mode, on, o) {
    o = o || {};
    var inst = !!o.instant, dl = o.delay || 0;
    var m = num(v.m), r = num(v.r), cmp = mode === "compare", has = r != null;
    var text = cmp ? (v.d && v.d !== DASH ? v.d : DASH) : v.m;
    var prev = this.val ? (this.mode === "compare" ? num(this.val.d) : num(this.val.m)) : null;
    var next = num(text);
    var dir = prev != null && next != null && next < prev ? -1 : 1;
    if (prev != null && next == null) dir = -1;
    this.num.set(text, dir, dl, inst);
    var showRep = cmp && has;
    if (has) this.rep.set(v.r, (this.val && num(this.val.r) > r) ? -1 : 1, dl, inst || this.repP.x < 0.02);
    var go = function (s, t, d) { if (inst) s.set(t); else s.to(t, d); };
    var entering = cmp && (!this.mode || this.mode !== "compare");
    go(this.mv, m, dl);
    if (has) { if (!this.val || this.rVis.x < 0.02 || inst) this.rv.set(r); else go(this.rv, r, dl); }
    else if (this.rVis.x < 0.02) this.rv.set(m);
    go(this.z, showRep ? 1 : 0, dl);
    // the gap grows out of the bar end once the zoom is under way, and goes first on the way back
    go(this.g, showRep ? 1 : 0, dl + (showRep && entering ? 0.09 : 0));
    go(this.fillP, cmp && !has ? 0 : 1, dl);
    go(this.rVis, has && !(cmp && !has) ? 1 : 0, dl);
    go(this.inkOn, !cmp && on ? 1 : 0, dl);
    go(this.e, on ? 1 : 0, dl);
    go(this.repP, showRep ? 1 : 0, dl + (showRep && entering ? 0.05 : 0));
    this.zero = !v.d || v.d === "0.00";
    this.sr.textContent = cmp ? (has ? text.replace(MINUS, "minus ") + ", reported " + v.r : "No reported value") : v.m;
    this.val = v; this.mode = mode;
    if (inst) this.render(); else this.anim.kick();
  };
  Cell.prototype.render = function () {
    var S = DATA.scale, z = this.z.x, rv = this.rv.x, mv = this.mv.x;
    // one linear map from AP to a fraction of the track, blended between the two states
    var X = function (v) { return (1 - z) * (v / S) + z * (0.5 + (v - rv) / (2 * SPAN)); };
    var x0 = X(0), xm = X(mv), xr = X(rv);
    var t = "translate3d(" + (x0 * 100).toFixed(3) + "%,0,0) scaleX(" + Math.max(0, xm - x0).toFixed(5) + ")";
    this.fill.style.transform = t; this.ink.style.transform = t;
    this.fill.style.opacity = clamp(this.fillP.x, 0, 1).toFixed(3);
    this.ink.style.opacity = (clamp(this.inkOn.x, 0, 1) * clamp(this.fillP.x, 0, 1)).toFixed(3);
    this.tick.style.transform = "translate3d(" + (xr * 100).toFixed(3) + "%,0,0)";
    this.tick.style.opacity = clamp(this.rVis.x, 0, 1).toFixed(3);
    var g = clamp(this.g.x, 0, 1.05), end = xm + g * (xr - xm);
    var minf = this.zero ? 0 : 1.5 / Math.max(60, barWidth) * clamp(g * 4, 0, 1);
    if (xr < xm) { seg(this.pos, Math.min(end, xm - minf), xm); seg(this.neg, 0, 0); }
    else { seg(this.neg, xm, Math.max(end, xm + minf)); seg(this.pos, 0, 0); }
    this.numWrap.style.setProperty("--e", clamp(this.e.x, 0, 1).toFixed(3));
    arrive(this.repWrap, this.repP.x, 4);
  };
  function seg(node, s, e) {
    s = clamp(s, -0.01, 1.01); e = clamp(e, -0.01, 1.01);
    if (e - s < 0.0004) { if (node.style.opacity !== "0") node.style.opacity = "0"; return; }
    node.style.opacity = "1";
    node.style.clipPath = "inset(0 " + ((1 - e) * 100).toFixed(3) + "% 0 " + (s * 100).toFixed(3) + "%)";
  }

  /* ================================================================ rows */
  var rows = {};       // id -> Row
  var groupRow = null; // the "Not ranked" header
  var band = { x: null, w: null };  // shared springs, set up below

  function Row(id) {
    var self = this;
    this.id = id;
    this.node = el("div", "lb-row");
    this.node.setAttribute("role", "row");
    this.band = el("i", "lb-band"); this.band.setAttribute("aria-hidden", "true");
    this.rankCell = el("span", "lb-rank"); this.rankCell.setAttribute("role", "cell");
    this.rank = new Odo("rank"); this.rankCell.appendChild(this.rank.node);
    this.rankSr = el("span", "lb-sr"); this.rankCell.appendChild(this.rankSr);
    this.method = el("span", "lb-method"); this.method.setAttribute("role", "rowheader");
    this.cells = [new Cell(false), new Cell(false), new Cell(false)];
    this.focus = new Cell(true);
    this.why = el("span", "lb-why");
    this.node.appendChild(this.band); this.node.appendChild(this.rankCell); this.node.appendChild(this.method);
    this.cells.forEach(function (c, i) { c.node.setAttribute("data-i", i); self.node.appendChild(c.node); });
    this.node.appendChild(this.focus.node);
    this.anim = new Anim(function () { self.render(); });
    this.y = this.anim.spring(0, "layout", 0.05);
    this.p = this.anim.spring(0, "fade", 0.002);
    this.leaving = false; this.present = false; this.h = 0; this.d = null;
  }
  Row.prototype.fill = function (d, bench, split, mode, o) {
    var first = !this.d;
    if (first || this.d.name !== d.name) {
      this.method.innerHTML = '<span class="lb-name"><a href="' + d.href + '">' + escapeHtml(d.name) + "</a>" +
        '<span class="lb-mark" title="Not ranked">&nbsp;‡</span></span><span class="lb-venue">' + escapeHtml(d.venue) + "</span>" +
        '<span class="lb-tags"></span>';
    }
    // implementation, weights and collision-filter setting of the row
    var tags = this.method.querySelector(".lb-tags");
    if (tags.textContent !== d.tags) tags.textContent = d.tags;
    this.method.querySelector(".lb-mark").style.display = d.ranked ? "none" : "";
    this.node.classList.toggle("lb-row--other", !d.ranked);
    if (d.why) { this.why.innerHTML = d.why; if (!this.why.parentNode) this.node.appendChild(this.why); }
    else if (this.why.parentNode) this.why.parentNode.removeChild(this.why);
    var rk = d.rank ? String(d.rank) : "";
    var prevRank = this.d && this.d.rank;
    this.rank.set(rk, prevRank && d.rank ? (d.rank < prevRank ? -1 : 1) : 1, o.delay || 0, o.instant);
    this.rankSr.textContent = d.rank ? String(d.rank) : "Not ranked";
    for (var i = 0; i < 3; i++) {
      this.cells[i].update({ m: d.m[i], r: d.r ? d.r[i] : null, d: d.d ? d.d[i] : null }, mode, i === split, o);
    }
    this.focus.update({ m: d.m[split], r: d.r ? d.r[split] : null, d: d.d ? d.d[split] : null }, mode, true, o);
    this.d = d;
  };
  Row.prototype.render = function () {
    var q = clamp(this.p.x, 0, 1), s = this.node.style;
    var rise = this.leaving ? 0 : (1 - q) * 6;
    s.transform = "translate3d(0," + (this.y.x + rise).toFixed(2) + "px,0)";
    s.opacity = q.toFixed(3);
    s.filter = still() ? "none" : blur((1 - q) * (this.leaving ? 3 : 4));
    if (this.leaving && q <= 0.001 && this.p.target() === 0) {
      s.visibility = "hidden";
    } else s.visibility = "";
  };
  function escapeHtml(t) { return String(t).replace(/[&<>"]/g, function (c) { return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]; }); }

  function Group() {
    var self = this;
    this.node = el("div", "lb-group");
    this.node.setAttribute("role", "row");
    this.band = el("i", "lb-band"); this.band.setAttribute("aria-hidden", "true");
    this.node.appendChild(this.band);
    var cell = el("span", null, "<b>Not ranked ‡</b> " + escapeHtml(DATA.notRanked));
    cell.setAttribute("role", "cell");
    this.node.appendChild(cell);
    this.anim = new Anim(function () { self.render(); });
    this.y = this.anim.spring(0, "layout", 0.05);
    this.p = this.anim.spring(0, "fade", 0.002);
    this.leaving = false; this.present = false; this.h = 0;
  }
  Group.prototype.render = Row.prototype.render;

  /* ================================================================ state and layout */
  var table = root.querySelector(".lb-table");
  var live = el("div", "lb-list lb-live");
  live.setAttribute("role", "rowgroup");
  var head = root.querySelector(".lb-head");
  var headBand = el("i", "lb-band"); headBand.setAttribute("aria-hidden", "true");
  head.insertBefore(headBand, head.firstChild);
  var after = [];
  var state = { bench: null, filter: null, split: 0, mode: "measured" };
  var order = [];       // items in display order
  var listAnim = new Anim(function () { renderList(); });
  var hv = listAnim.spring(0, "layout", 0.05);  // visual height of the list
  var layoutH = 0;

  function checked(name) { var i = root.querySelector('input[name="' + name + '"]:checked'); return i ? i.value : null; }
  function benchRows(key, filter, split) {
    var B = DATA.benches[key], list = B.rows[filter].map(function (r) { return r; });
    var by = function (a, b) { return (parseFloat(b.m[split]) - parseFloat(a.m[split])) || (a.name.toLowerCase() < b.name.toLowerCase() ? -1 : 1); };
    var ranked = list.filter(function (r) { return r.ranked; }).sort(by);
    var other = list.filter(function (r) { return !r.ranked; }).sort(by);
    var copy = function (r, rank) { var c = {}; for (var k in r) c[k] = r[k]; c.rank = rank; return c; };
    return {
      ranked: ranked.map(function (r, i) { return copy(r, i + 1); }),
      other: other.map(function (r) { return copy(r, null); })
    };
  }

  function apply(changed, instant) {
    var R = benchRows(state.bench, state.filter, state.split);
    var want = R.ranked.concat(R.other.length ? ["group"] : [], R.other);
    var benchChanged = changed === "bench";
    var keys = {}, items = [];
    want.forEach(function (d) {
      var item = d === "group" ? (groupRow || (groupRow = new Group())) : (rows[d.id] || (rows[d.id] = new Row(d.id)));
      var shown = item.present && !item.leaving;
      var fading = item.leaving && item.p.x >= 0.05;
      item.fresh = !shown && !fading;  // enters from nothing
      if (d !== "group") item.fill(d, state.bench, state.split, state.mode, { instant: instant || item.fresh, delay: 0 });
      if (!item.node.parentNode) live.appendChild(item.node);
      keys[d === "group" ? "group" : d.id] = true;
      items.push(item);
    });
    // rows that leave fade where they are
    order.forEach(function (item) {
      if (keys[item === groupRow ? "group" : item.id] || item.leaving) return;
      item.leaving = true;
      item.node.style.zIndex = "0";
      item.p.k = PRESET.exit[0]; item.p.c = PRESET.exit[1];
      if (instant) { item.p.set(0); item.render(); } else item.p.to(0);
    });
    // heights once the content of the new state is in place
    items.forEach(function (item) { item.node.style.visibility = ""; item.h = item.node.offsetHeight; });
    var y = 0, n = 0;
    items.forEach(function (item) {
      item.p.k = PRESET.fade[0]; item.p.c = PRESET.fade[1];
      if (item.fresh) {
        // new rows blur in at their place once the rows that travel have passed
        item.y.set(y);
        if (instant) item.p.set(1);
        else { item.p.set(0); item.p.to(1, (benchChanged ? 0.17 : 0) + n++ * 0.03); }
        item.node.style.zIndex = "1";
      } else {
        // rows that persist travel to their new place, after the leaving rows have faded
        var from = item.y.x;
        item.node.style.zIndex = y < from - 0.5 ? "3" : y > from + 0.5 ? "2" : "1";
        if (instant) item.y.set(y); else item.y.to(y, benchChanged ? 0.08 : 0);
        if (instant) item.p.set(1); else item.p.to(1);
      }
      item.leaving = false; item.present = true;
      if (instant) item.render(); else item.anim.kick();
      y += item.h;
    });
    // DOM order follows the display order, for assistive technology
    items.forEach(function (item) { live.appendChild(item.node); });
    var gone = order.filter(function (i) { return i.leaving; });
    gone.forEach(function (item) { live.insertBefore(item.node, live.firstChild); });
    order = items.concat(gone);
    // the list height: the content below follows with a transform
    if (instant) { hv.set(y); layoutH = y; live.style.height = y + "px"; renderList(); }
    else {
      layoutH = Math.max(layoutH, y, Math.ceil(hv.x));
      live.style.height = layoutH + "px";
      hv.to(y);
    }
    placeBands(instant);
    if (!instant) announce();
  }

  function renderList() {
    var off = hv.x - layoutH;
    if (!listAnim.springs.some(function (s) { return s.x !== s.t || s.wait > 0; }) && layoutH !== hv.t) {
      layoutH = hv.t; live.style.height = layoutH + "px"; off = 0;
    }
    var t = Math.abs(off) < 0.05 ? "" : "translate3d(0," + off.toFixed(2) + "px,0)";
    after.forEach(function (n) { n.style.transform = t; });
  }
  // remove rows that finished leaving
  setInterval(function () {
    order = order.filter(function (item) {
      if (item.leaving && item.p.x <= 0.001 && !item.anim.on) {
        if (item.node.parentNode) item.node.parentNode.removeChild(item.node);
        item.present = false;
        return false;
      }
      return true;
    });
  }, 1000);

  /* The band behind the column of the ranking split: one pair of springs, drawn in every row. */
  var bandAnim = new Anim(function () { renderBands(); });
  band.x = bandAnim.spring(0, "layout", 0.05);
  band.w = bandAnim.spring(100, "layout", 0.05);
  function placeBands(instant) {
    var hc = head.querySelector('.lb-hcell[data-i="' + state.split + '"]');
    if (!hc || phoneMQ.matches) return;
    var gap = parseFloat(getComputedStyle(head).columnGap) || 0;
    var x = hc.offsetLeft - gap / 2, w = hc.offsetWidth + gap;
    if (instant || band.x.x === 0) { band.x.set(x); band.w.set(w); renderBands(); }
    else { band.x.to(x); band.w.to(w); }
  }
  function renderBands() {
    var t = "translate3d(" + band.x.x.toFixed(2) + "px,0,0) scaleX(" + (band.w.x / 100).toFixed(4) + ")";
    headBand.style.transform = t;
    Object.keys(rows).forEach(function (k) { rows[k].band.style.transform = t; });
    if (groupRow) groupRow.band.style.transform = t;
  }

  /* ================================================================ segmented controls */
  function Seg(group) {
    var self = this;
    this.g = group;
    this.labels = Array.prototype.slice.call(group.querySelectorAll("label"));
    this.spans = this.labels.map(function (l) { return l.querySelector("span"); });
    this.thumb = el("i", "lb-thumb");
    this.ink = el("span", "lb-seg-ink");
    this.ink.setAttribute("aria-hidden", "true");
    this.copies = this.spans.map(function (s) { var c = el("span", null, s.innerHTML); self.ink.appendChild(c); return c; });
    group.appendChild(this.thumb); group.appendChild(this.ink);
    group.classList.add("is-live");
    this.anim = new Anim(function () { self.render(); });
    this.x = this.anim.spring(0, "thumb", 0.05);
    this.w = this.anim.spring(0, "thumb", 0.05);
    this.measure();
  }
  Seg.prototype.measure = function () {
    var self = this;
    var g = this.g.getBoundingClientRect(), bl = this.g.clientLeft;
    // the padding box without rounding: the thumb (100 % wide) scales against this width
    this.W = g.width - 2 * bl;
    this.geo = this.spans.map(function (s) { var r = s.getBoundingClientRect(); return [r.left - g.left - bl, r.width]; });
    this.copies.forEach(function (c, i) {
      c.style.position = "absolute"; c.style.top = "0"; c.style.bottom = "0";
      c.style.left = self.geo[i][0] + "px"; c.style.width = self.geo[i][1] + "px";
      c.style.boxSizing = "border-box";
    });
  };
  Seg.prototype.select = function (instant) {
    var i = this.labels.findIndex(function (l) { return l.querySelector("input").checked; });
    if (i < 0) return;
    var g = this.geo[i];
    if (instant) { this.x.set(g[0]); this.w.set(g[1]); this.render(); }
    else { this.x.to(g[0]); this.w.to(g[1]); }
  };
  Seg.prototype.render = function () {
    var x = this.x.x, w = Math.max(0, this.w.x), W = this.W || 1;
    this.thumb.style.transform = "translate3d(" + x.toFixed(2) + "px,0,0) scaleX(" + (w / W).toFixed(5) + ")";
    this.ink.style.clipPath = "inset(0 " + Math.max(0, W - x - w).toFixed(2) + "px 0 " + Math.max(0, x).toFixed(2) + "px)";
  };

  /* Labels of the two benchmark families (split buttons, column headers): blur cross-fade. */
  var famAnim = new Anim(function () { renderFamily(); });
  var famP = famAnim.spring(0, "fade", 0.002);  // 0: GraspNet-1Billion labels, 1: GraspClutter6D
  function renderFamily() {
    var p = clamp(famP.x, 0, 1), toGc = famP.target() === 1;
    root.querySelectorAll(".lb-g1b").forEach(function (n) { arrive(n, 1 - p, toGc ? -4 : 4); });
    root.querySelectorAll(".lb-gc6d").forEach(function (n) { arrive(n, p, toGc ? 4 : -4); });
  }

  /* ================================================================ tabs */
  var tabs = root.querySelector(".lb-tabs");
  var tabLine = tabs.querySelector(".lb-tabline");
  var tabLabels = Array.prototype.slice.call(tabs.querySelectorAll(".lb-tab"));
  var tabInk = tabLabels.map(function (l) {
    var span = l.querySelector("span"), ink = el("span", "lb-tab-ink", span.innerHTML);
    ink.setAttribute("aria-hidden", "true");
    span.appendChild(ink);
    return ink;
  });
  var tabAnim = new Anim(function () { renderTabs(); });
  var tl = { a: tabAnim.spring(0, "layout", 0.05), b: tabAnim.spring(0, "layout", 0.05) };
  var tabOn = tabInk.map(function () { return tabAnim.spring(0, "fade", 0.002); });
  root.classList.add("is-live");
  function placeTab(instant) {
    var i = tabLabels.findIndex(function (l) { return l.querySelector("input").checked; });
    var span = tabLabels[i].querySelector("span");
    var vertical = phoneMQ.matches;
    var a = vertical ? tabLabels[i].offsetTop : tabLabels[i].offsetLeft;
    var b = vertical ? span.offsetHeight : span.offsetWidth;
    if (instant) { tl.a.set(a); tl.b.set(b); } else { tl.a.to(a); tl.b.to(b); }
    tabOn.forEach(function (s, k) { if (instant) s.set(k === i ? 1 : 0); else s.to(k === i ? 1 : 0); });
    if (instant) renderTabs(); else tabAnim.kick();
  }
  function renderTabs() {
    var vertical = phoneMQ.matches;
    var W = vertical ? tabs.clientHeight : tabs.clientWidth;
    tabLine.style.transform = vertical
      ? "translate3d(0," + tl.a.x.toFixed(2) + "px,0) scaleY(" + (tl.b.x / Math.max(1, W)).toFixed(5) + ")"
      : "translate3d(" + tl.a.x.toFixed(2) + "px,0,0) scaleX(" + (tl.b.x / Math.max(1, W)).toFixed(5) + ")";
    tabOn.forEach(function (s, k) { tabInk[k].style.opacity = clamp(s.x, 0, 1).toFixed(3); });
  }

  /* ================================================================ caption, legend, header */
  var caption = root.querySelector("[data-caption]");
  var capParts = [];
  (function buildCaption() {
    caption.innerHTML = "";
    for (var i = 0; i < 4; i++) {
      var part = el("span", "lb-cap-part"), inner = el("span", "lb-cap-text");
      part.appendChild(inner);
      caption.appendChild(part);
      if (i < 3) caption.appendChild(document.createTextNode(" "));
      var P = { node: part, text: null, inner: inner };
      P.anim = new Anim((function (P) { return function () { renderPart(P); }; })(P));
      P.inP = P.anim.spring(1, "fade", 0.002);
      capParts.push(P);
    }
  })();
  function captionTexts() {
    var B = DATA.benches[state.bench];
    return [DATA.values[state.mode], B.scope, DATA.filters[state.filter], B.ranked[state.split]];
  }
  // Parts whose text changes, or that move because an earlier part changed length, cross-fade:
  // the old words fade where they stood and the new words blur in where they settle.
  // Words that neither change nor move stay still.
  function setCaption(instant) {
    var texts = captionTexts();
    var before = capParts.map(function (P) {
      var r = P.inner.getBoundingClientRect();
      return { x: P.node.offsetLeft, y: P.node.offsetTop, w: r.width, h: r.height, html: P.inner.innerHTML, p: P.inP.x, text: P.text };
    });
    capParts.forEach(function (P, i) { if (P.text !== texts[i]) { P.inner.textContent = texts[i]; P.text = texts[i]; } });
    capParts.forEach(function (P, i) {
      var B = before[i];
      if (instant || B.text == null) { P.inP.set(1); renderPart(P); return; }
      var moved = Math.abs(B.x - P.node.offsetLeft) > 0.5 || Math.abs(B.y - P.node.offsetTop) > 0.5;
      if (B.text === P.text && !moved) return;
      var old = el("span", "lb-cap-old", B.html);
      old.setAttribute("aria-hidden", "true");
      old.style.left = B.x + "px"; old.style.top = B.y + "px";
      old.style.width = Math.ceil(B.w + 1) + "px";
      if (B.h < 24) old.style.whiteSpace = "nowrap";
      caption.appendChild(old);
      var O = {}; O.anim = new Anim(function () {
        arrive(old, O.p.x, -4);
        if (O.p.x <= 0.002 && O.p.t === 0 && old.parentNode) old.parentNode.removeChild(old);
      });
      O.p = O.anim.spring(clamp(B.p, 0, 1), "fade", 0.002); O.p.to(0);
      arrive(old, O.p.x, -4);
      P.inP.set(0); P.inP.to(1, 0.05);
      renderPart(P);
    });
  }
  function renderPart(P) {
    arrive(P.inner, P.inP.x, 4);
  }


  var legends = Array.prototype.slice.call(root.querySelectorAll(".lb-leg"));
  var legAnim = new Anim(function () {
    var toCmp = legP.target() === 1;
    arrive(legends[0], 1 - legP.x, toCmp ? -4 : 4);
    arrive(legends[1], legP.x, toCmp ? 4 : -4);
    legends[0].style.visibility = legP.x > 0.995 ? "hidden" : "visible";
    legends[1].style.visibility = legP.x < 0.005 ? "hidden" : "visible";
  });
  var legP = legAnim.spring(0, "fade", 0.002);

  var hcells = Array.prototype.slice.call(head.querySelectorAll(".lb-hcell[data-i]"));
  var hAnim = new Anim(function () { hcells.forEach(function (h, i) { h.style.setProperty("--e", clamp(hE[i].x, 0, 1).toFixed(3)); }); });
  var hE = hcells.map(function () { return hAnim.spring(0, "fade", 0.002); });
  var hFocus = head.querySelector(".lb-hcell--focus");
  var hFocusText = null;
  function setFocusHead(instant) {
    var label = DATA.benches[state.bench].labels[state.split];
    if (label === hFocusText) return;
    var prev = hFocus.querySelector("i:not(.lb-old)");
    var n = el("i", null, escapeHtml(label));
    n.style.fontStyle = "normal"; n.style.gridArea = "1 / 1";
    hFocus.appendChild(n);
    if (prev && !instant) {
      prev.classList.add("lb-old");
      var A = new Anim(function () { arrive(prev, a.x, -4); arrive(n, b.x, 4); if (a.x <= 0.002 && a.t === 0 && prev.parentNode) prev.parentNode.removeChild(prev); });
      var a = A.spring(1, "fade", 0.002), b = A.spring(0, "fade", 0.002);
      a.to(0); b.to(1, 0.04);
    } else if (prev) prev.parentNode.removeChild(prev);
    hFocusText = label;
  }

  var liveRegion = root.querySelector("[data-live]");
  function announce() {
    var B = DATA.benches[state.bench];
    liveRegion.textContent = B.tab + ". " + DATA.filters[state.filter] + " " + B.ranked[state.split] + " " + DATA.values[state.mode];
  }

  /* ================================================================ wiring */
  var segs = Array.prototype.slice.call(root.querySelectorAll(".lb-seg")).map(function (g) { return new Seg(g); });

  // The "All results" fold below the list follows the benchmark: its title blurs in.
  var allNode = null;
  var allAnim = new Anim(function () {
    if (!allNode) return;
    arrive(allNode, allP.x, 4);
    if (allP.x >= 1 && allP.t === 1) clearStyle(allNode);
  });
  var allP = allAnim.spring(1, "fade", 0.002);
  function clearStyle(n) { n.style.opacity = ""; n.style.filter = ""; n.style.transform = ""; }
  function showAll(instant) {
    var n = document.querySelector(".lb-after > .lb-all-" + state.bench);
    if (!n || n === allNode) return;
    if (allNode) clearStyle(allNode);
    allNode = n;
    if (instant || still()) { allP.set(1); clearStyle(n); return; }
    allP.set(0); arrive(n, 0, 4); allP.to(1, 0.12);
  }

  function sync(changed, instant) {
    var prevBench = state.bench;
    state.bench = checked("lb-bench") || "realsense";
    state.filter = checked("lb-filter") || DATA.filterOrder[0];
    state.split = +(checked("lb-split") || 0);
    state.mode = checked("lb-mode") || "measured";
    var gc = DATA.benches[state.bench].family === "gc6d";
    if (instant) famP.set(gc ? 1 : 0); else famP.to(gc ? 1 : 0);
    famAnim.kick();
    if (instant) renderFamily();
    if (instant) legP.set(state.mode === "compare" ? 1 : 0); else legP.to(state.mode === "compare" ? 1 : 0);
    legAnim.kick();
    hE.forEach(function (s, i) { if (instant) s.set(i === state.split ? 1 : 0); else s.to(i === state.split ? 1 : 0); });
    hAnim.kick();
    if (instant) hAnim.render();
    segs.forEach(function (s) { s.select(instant); });
    placeTab(instant);
    setCaption(instant);
    setFocusHead(instant);
    apply(changed || (prevBench !== state.bench ? "bench" : "other"), instant);
    showAll(instant || prevBench === state.bench && allNode != null);
  }

  root.addEventListener("change", function (ev) {
    var n = ev.target.name;
    if (n === "lb-bench") sync("bench");
    else if (n === "lb-filter") sync("filter");
    else if (n === "lb-split") sync("split");
    else if (n === "lb-mode") sync("mode");
  });

  // The caption keeps the height of its longest state at the current width, so a change of
  // state never moves the header and the rows below it.
  function reserveCaption() {
    var m = caption.cloneNode(false);
    m.removeAttribute("data-caption");
    m.setAttribute("aria-hidden", "true");
    m.style.cssText = "position:absolute;visibility:hidden;left:0;top:0;min-height:0;width:" + caption.clientWidth + "px";
    caption.parentNode.appendChild(m);
    var h = 0;
    Object.keys(DATA.values).forEach(function (v) {
      DATA.order.forEach(function (b) {
        var B = DATA.benches[b];
        B.ranked.forEach(function (r) {
          DATA.filterOrder.forEach(function (f) {
            m.innerHTML = [DATA.values[v], B.scope, DATA.filters[f], r].map(function (t) { return '<span class="lb-cap-part"><span>' + escapeHtml(t) + "</span></span>"; }).join(" ");
            h = Math.max(h, m.getBoundingClientRect().height);
          });
        });
      });
    });
    m.parentNode.removeChild(m);
    caption.style.minHeight = Math.ceil(h) + "px";
  }

  function relayout() {
    reserveCaption();
    var probe = live.querySelector(".lb-cell:not(.lb-cell--focus) .lb-bar");
    if (probe && probe.offsetWidth) barWidth = probe.offsetWidth;
    segs.forEach(function (s) { s.measure(); s.select(true); });
    placeTab(true);
    // heights may change with the width: place every row again without motion
    var y = 0;
    order.filter(function (i) { return !i.leaving; }).forEach(function (item) {
      item.h = item.node.offsetHeight; item.y.set(y); item.render(); y += item.h;
    });
    hv.set(y); layoutH = y; live.style.height = y + "px"; renderList();
    placeBands(true);
  }

  // start: the live list takes the place of the static lists, in the same state
  table.appendChild(live);
  var node = root.nextElementSibling;
  while (node) { after.push(node); node = node.nextElementSibling; }
  var footer = document.querySelector(".md-footer");
  if (footer) after.push(footer);
  after.forEach(function (n) { n.style.willChange = "transform"; });
  sync("init", true);
  relayout();
  var lastW = table.clientWidth;
  if (window.ResizeObserver) {
    new ResizeObserver(function () {
      if (table.clientWidth !== lastW) { lastW = table.clientWidth; relayout(); }
    }).observe(table);
  }
  phoneMQ.addEventListener && phoneMQ.addEventListener("change", function () { relayout(); });
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(function () { relayout(); });
})();
