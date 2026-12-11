/* Leaderboard rows of the home page (overrides/home.html).
 *
 * The block shows the ranked rows of one benchmark at a time: GraspNet-1Billion with the
 * RealSense camera, then with the Kinect camera, then GraspClutter6D. On each change the rows
 * travel to their new rank (FLIP on transform only), rows that enter blur in, rows that leave
 * fade, bars spring to the measured AP, digits roll and the ticks of the reported values drop
 * in. A new choice mid-flight retargets every spring from its position and velocity. The
 * benchmarks change on their own while the block is in view and the pointer or the focus is
 * elsewhere; `prefers-reduced-motion: reduce` gives instant changes and no autoplay.
 * The rows and their data are written by tools/make_home_page.py. */
(function () {
  "use strict";
  var root = document.querySelector("[data-gp-hero]");
  var source = root && root.querySelector("[data-gp-hero-data]");
  if (!root || !source) return;
  var DATA = JSON.parse(source.textContent);

  var DWELL_MS = 4200, FIRST_MS = 2600, STAGGER_MS = 32;
  var reduce = window.matchMedia("(prefers-reduced-motion: reduce)");

  /* ------------------------------------------------------------------ springs */
  var K = 170, C = 2 * 0.82 * Math.sqrt(170);      // layout and values, overshoot < 1.5 %
  var KS = 260, CS = 2 * 0.9 * Math.sqrt(260);     // opacity, blur, digits
  function Spring(x, k, c) { this.x = x; this.v = 0; this.t = x; this.k = k || K; this.c = c || C; }
  Spring.prototype.step = function (dt) { var a = -this.k * (this.x - this.t) - this.c * this.v; this.v += a * dt; this.x += this.v * dt; };
  Spring.prototype.done = function (eps) { eps = eps || 1e-3; return Math.abs(this.x - this.t) < eps && Math.abs(this.v) < eps * 10; };
  Spring.prototype.snap = function () { this.x = this.t; this.v = 0; };

  /* ------------------------------------------------------------------ rolling digits */
  function Roller(el) { this.el = el; this.slots = []; this.sr = el.parentNode.querySelector(".gp-hero__sr"); this.build(); }
  Roller.prototype.build = function () {
    var text = this.el.getAttribute("data-value");
    this.el.textContent = "";
    this.el.setAttribute("aria-hidden", "true");
    for (var i = 0; i < text.length; i++) {
      var ch = text[i], slot = document.createElement("span");
      if (!/\d| /.test(ch)) { slot.className = "gp-hero__sep"; slot.textContent = ch; this.el.appendChild(slot); this.slots.push(null); continue; }
      slot.className = "gp-hero__digit";
      this.el.appendChild(slot);
      var s = { el: slot, layers: [] };
      s.layers.push(this.layer(s, ch === " " ? "" : ch, 0));
      this.slots.push(s);
    }
  };
  Roller.prototype.layer = function (slot, ch, y) {
    var span = document.createElement("span");
    span.className = "gp-hero__glyph"; span.textContent = ch;
    slot.el.appendChild(span);
    var L = { el: span, ch: ch, y: new Spring(y, KS, CS), op: new Spring(y === 0 ? 1 : 0, KS, CS), at: 0, dir: 0 };
    L.y.t = 0; L.op.t = 1;
    return L;
  };
  Roller.prototype.set = function (text, now, dir, instant) {
    var k = 0;
    for (var i = 0; i < text.length; i++) {
      var s = this.slots[i];
      if (!s) continue;
      var ch = text[i] === " " ? "" : text[i];
      var top = s.layers[s.layers.length - 1];
      if (top.ch === ch && !top.gone) continue;
      var at = now + (k++) * 24;
      if (instant) {
        s.layers.forEach(function (M) { M.el.remove(); });
        var I = this.layer(s, ch, 0); I.y.snap(); I.op.snap(); s.layers = [I];
        continue;
      }
      s.layers.forEach(function (M) { if (!M.gone) { M.gone = true; M.at = at; M.dir = dir; } });
      var L = this.layer(s, ch, dir);
      L.at = at; L.y.t = dir; L.op.t = 0; L.enter = true;
      s.layers.push(L);
    }
    if (this.sr) this.sr.textContent = text.trim();
  };
  Roller.prototype.step = function (dt, now) {
    var busy = false;
    this.slots.forEach(function (s) {
      if (!s) return;
      s.layers = s.layers.filter(function (L) {
        if (now >= L.at) {
          if (L.enter) { L.y.t = 0; L.op.t = 1; L.enter = false; }
          if (L.gone) { L.y.t = -L.dir; L.op.t = 0; }
        }
        L.y.step(dt); L.op.step(dt);
        var moving = !(L.y.done(2e-3) && L.op.done(4e-3)) || L.enter;
        busy = busy || moving;
        if (L.gone && !moving && now >= L.at) { L.el.remove(); return false; }
        return true;
      });
    });
    return busy;
  };
  Roller.prototype.draw = function () {
    this.slots.forEach(function (s) {
      if (!s) return;
      s.layers.forEach(function (L) {
        var y = L.y.x, o = Math.max(0, Math.min(1, L.op.x)), b = Math.min(4, Math.abs(y) * 4);
        L.el.style.transform = "translateY(" + (y * 100).toFixed(2) + "%)";
        L.el.style.opacity = o.toFixed(3);
        L.el.style.filter = b > 0.05 ? "blur(" + b.toFixed(2) + "px)" : "";
      });
    });
  };

  /* ------------------------------------------------------------------ cross-fading text */
  /* The element holds the text shown (a .gp-hero__swap) and a hidden copy of every text. All
   * of them stand in one cell of a grid, which takes the height of the longest text. */
  function Swap(el) {
    this.el = el;
    var it = { el: el.querySelector(".gp-hero__swap"), op: new Spring(1, KS, CS) };
    this.items = [it];
  }
  Swap.prototype.item = function (text, op) {
    var span = document.createElement("span");
    span.className = "gp-hero__swap"; span.textContent = text;
    this.el.appendChild(span);
    var it = { el: span, op: new Spring(op, KS, CS) }; it.op.t = 1;
    return it;
  };
  Swap.prototype.set = function (text, instant) {
    this.items.forEach(function (it) { it.op.t = 0; it.gone = true; });
    var it = this.item(text, instant ? 1 : 0);
    if (instant) { this.items.forEach(function (o) { o.el.remove(); }); this.items = [it]; return; }
    this.items.push(it);
  };
  Swap.prototype.step = function (dt) {
    var busy = false;
    this.items = this.items.filter(function (it) {
      it.op.step(dt);
      var moving = !it.op.done(4e-3);
      busy = busy || moving;
      if (it.gone && !moving) { it.el.remove(); return false; }
      return true;
    });
    return busy;
  };
  Swap.prototype.draw = function () {
    this.items.forEach(function (it) {
      var o = Math.max(0, Math.min(1, it.op.x)), r = 1 - o;
      it.el.style.opacity = o.toFixed(3);
      it.el.style.filter = r > 0.01 ? "blur(" + (r * 4).toFixed(2) + "px)" : "";
      it.el.style.transform = r > 0.002 ? "translateY(" + ((it.gone ? -4 : 4) * r).toFixed(2) + "px)" : "";
    });
  };

  /* ------------------------------------------------------------------ rows */
  var list = root.querySelector(".gp-hero__rows");
  var rowEls = Array.prototype.slice.call(root.querySelectorAll(".gp-hero__row"));
  var rows = {};
  var rowH = 1;
  rowEls.forEach(function (el, index) {
    // Each row keeps the stacking of its place in the generated list while the list follows
    // the ranks (order() below). Rows that cross paint in the same order on every change.
    el.style.zIndex = String(index + 1);
    var key = el.getAttribute("data-key");
    var slot = +el.getAttribute("data-slot");
    var on = slot >= 0;
    rows[key] = {
      el: el, key: key,
      y: new Spring(on ? slot : 0), op: new Spring(on ? 1 : 0, KS, CS), blur: new Spring(on ? 0 : 4, KS, CS),
      rise: new Spring(0, KS, CS),
      bar: new Spring(+el.getAttribute("data-bar")), tick: new Spring(+el.getAttribute("data-tick")),
      tickOp: new Spring(el.getAttribute("data-has-tick") === "1" ? 1 : 0, KS, CS), tickY: new Spring(0, K, C),
      fill: el.querySelector(".gp-hero__fill"), tickEl: el.querySelector(".gp-hero__tick"),
      value: new Roller(el.querySelector("[data-roll=value]")), rank: new Roller(el.querySelector("[data-roll=rank]")),
      at: 0, job: null, on: on
    };
  });
  function allRows() { return Object.keys(rows).map(function (k) { return rows[k]; }); }
  function springs(r) { return [r.y, r.op, r.blur, r.rise, r.bar, r.tick, r.tickOp, r.tickY]; }

  /* ------------------------------------------------------------------ segmented control */
  var track = root.querySelector(".gp-hero__track");
  var pill = root.querySelector(".gp-hero__pill");
  var ink = root.querySelector(".gp-hero__ink");
  var opts = Array.prototype.slice.call(root.querySelectorAll(".gp-hero__opt"));
  var geo = [], trackW = 0;
  var px = new Spring(0), pw = new Spring(0);
  var swaps = Array.prototype.slice.call(root.querySelectorAll("[data-swap]")).map(function (el) { var s = new Swap(el); s.key = el.getAttribute("data-swap"); return s; });
  function measure() {
    trackW = track.scrollWidth;
    geo = opts.map(function (o) { return [o.offsetLeft, o.offsetWidth]; });
    rowH = rowEls[0].offsetHeight;
  }

  /* ------------------------------------------------------------------ state */
  var current = 0;
  function select(b, o) {
    o = o || {};
    if (b === current && !o.force) return;
    first = false;
    var instant = reduce.matches || o.instant, now = performance.now();
    current = b;
    var board = DATA.boards[b];
    px.t = geo[b][0]; pw.t = geo[b][1];
    opts.forEach(function (el, i) { el.setAttribute("aria-checked", i === b ? "true" : "false"); el.tabIndex = i === b ? 0 : -1; });
    var seen = {};
    board.rows.forEach(function (row, slot) {
      var r = rows[row.key]; seen[row.key] = true;
      var job = { slot: slot, row: row };
      if (r.on) {               // travels to its new rank
        r.at = now + slot * STAGGER_MS; r.job = job; r.kind = "move";
      } else {                  // enters in place, blurred, then sharpens
        r.y.x = r.y.t = slot; r.y.v = 0; r.rise.x = 8; r.rise.t = 8;
        r.bar.x = 0; r.bar.v = 0; r.bar.t = 0; r.tick.x = r.tick.t = row.reported === null ? 0 : row.reported / 100;
        r.tickOp.x = r.tickOp.t = 0;
        r.value.set(row.text, now, 1, true); r.rank.set(String(slot + 1), now, 1, true);
        r.at = now + 120 + slot * STAGGER_MS; r.job = job; r.kind = "enter";
      }
      r.on = true;
      r.el.removeAttribute("aria-hidden");
    });
    allRows().forEach(function (r) {
      if (!seen[r.key] && r.on) {
        r.on = false; r.kind = "leave"; r.at = now; r.job = null; r.op.t = 0; r.blur.t = 4; r.rise.t = -6; r.tickOp.t = 0;
        r.el.setAttribute("aria-hidden", "true");
      }
    });
    order(board.rows.map(function (row) { return row.key; }));
    swaps.forEach(function (s) { s.set(board[s.key], instant); });
    list.setAttribute("aria-label", board.label);
    if (instant) {
      allRows().forEach(function (r) { if (r.job) apply(r, now, true); springs(r).forEach(function (s) { s.snap(); }); r.value.draw(); });
      [px, pw].forEach(function (s) { s.snap(); });
      draw();
      return;
    }
    kick();
  }
  /* Puts the <li>s in the order of the ranks of the board, then the hidden rows in their
   * generated order. Assistive technology reads the list in this order. The place of a row on
   * screen comes from its transform. */
  function order(keys) {
    var want = keys.map(function (k) { return rows[k].el; });
    rowEls.forEach(function (el) { if (want.indexOf(el) < 0) want.push(el); });
    want.forEach(function (el, i) { if (list.children[i] !== el) list.insertBefore(el, list.children[i] || null); });
  }
  function apply(r, now, instant) {
    var j = r.job, row = j.row, prev = r.y.t;
    r.job = null;
    r.y.t = j.slot; r.op.t = 1; r.blur.t = 0; r.rise.t = 0;
    r.bar.t = row.value / 100;
    var had = r.tickOp.t > 0.5, has = row.reported !== null;
    if (has) {
      if (!had) { r.tick.x = r.tick.t = row.reported / 100; r.tickY.x = -1; r.tickY.v = 0; }
      r.tick.t = row.reported / 100; r.tickOp.t = 1; r.tickY.t = 0;
    } else { r.tickOp.t = 0; r.tickY.t = 1; }
    if (r.kind === "move") {
      var dir = row.value >= r.lastValue ? 1 : -1;
      r.value.set(row.text, now + 60, dir, instant);
      r.rank.set(String(j.slot + 1), now + 60, j.slot <= prev ? 1 : -1, instant);
    }
    r.lastValue = row.value;
  }

  /* ------------------------------------------------------------------ loop */
  var raf = 0, last = 0;
  function kick() { if (!raf && running()) { last = performance.now(); raf = requestAnimationFrame(frame); } }
  function frame() {
    raf = 0;
    var now = performance.now(), dt = Math.min(0.05, (now - last) / 1000), busy = false;
    last = now;
    allRows().forEach(function (r) { if (r.job && now >= r.at) apply(r, now, false); });
    var n = Math.max(1, Math.ceil(dt / (1 / 240))), h = dt / n;
    for (var s = 0; s < n; s++) {
      allRows().forEach(function (r) { springs(r).forEach(function (sp) { sp.step(h); }); });
      [px, pw].forEach(function (sp) { sp.step(h); });
    }
    allRows().forEach(function (r) {
      busy = r.value.step(dt, now) || busy;
      busy = r.rank.step(dt, now) || busy;
      busy = busy || !!r.job || !springs(r).every(function (sp) { return sp.done(2e-3); });
    });
    swaps.forEach(function (w) { busy = w.step(dt) || busy; });
    busy = busy || ![px, pw].every(function (sp) { return sp.done(0.05); });
    draw();
    if (busy) raf = requestAnimationFrame(frame);
    else { allRows().forEach(function (r) { springs(r).forEach(function (sp) { sp.snap(); }); }); [px, pw].forEach(function (sp) { sp.snap(); }); draw(); schedule(DWELL_MS); }
  }
  function draw() {
    allRows().forEach(function (r) {
      var st = r.el.style, o = Math.max(0, Math.min(1, r.op.x)), b = Math.max(0, r.blur.x);
      st.transform = "translateY(" + (r.y.x * rowH + r.rise.x).toFixed(2) + "px)";
      // a row in flight dims with its speed, so rows that cross stay legible
      st.opacity = (o * (1 - Math.min(0.45, Math.abs(r.y.v) * 0.06))).toFixed(3);
      st.filter = b > 0.05 ? "blur(" + b.toFixed(2) + "px)" : "";
      st.visibility = o < 0.002 ? "hidden" : "visible";
      r.fill.style.transform = "scaleX(" + Math.max(0, r.bar.x).toFixed(4) + ")";
      var to = Math.max(0, Math.min(1, r.tickOp.x));
      r.tickEl.style.transform = "translateX(" + (r.tick.x * 100).toFixed(3) + "cqw) translateY(" + (r.tickY.x * 14).toFixed(2) + "px)";
      r.tickEl.style.opacity = to.toFixed(3);
      r.value.draw(); r.rank.draw();
    });
    swaps.forEach(function (w) { w.draw(); });
    var rr = Math.max(0, trackW - px.x - pw.x);
    pill.style.clipPath = ink.style.clipPath = "inset(0px " + rr.toFixed(2) + "px 0px " + px.x.toFixed(2) + "px round 999px)";
  }

  /* ------------------------------------------------------------------ autoplay and visibility */
  var visible = false, hovered = false, timer = 0, userTook = 0, first = true;
  function running() { return visible && !document.hidden; }
  function schedule(wait) {
    clearTimeout(timer); timer = 0;
    if (!running() || hovered || reduce.matches || raf) return;
    if (first) wait = FIRST_MS;
    if (userTook) wait = Math.max(wait, userTook + 10000 - performance.now());
    timer = setTimeout(function () { timer = 0; if (running() && !hovered) select((current + 1) % DATA.boards.length); }, wait);
  }
  function onVisibility() {
    if (running()) { measure(); kick(); schedule(FIRST_MS); }
    else { clearTimeout(timer); timer = 0; if (raf) { cancelAnimationFrame(raf); raf = 0; } }
  }
  if ("IntersectionObserver" in window) {
    new IntersectionObserver(function (es) { var v = es[es.length - 1].isIntersecting; if (v !== visible) { visible = v; onVisibility(); } }, { threshold: 0.2 }).observe(root);
  } else { visible = true; }
  document.addEventListener("visibilitychange", onVisibility);
  root.addEventListener("pointerenter", function (e) { if (e.pointerType === "mouse") { hovered = true; clearTimeout(timer); timer = 0; } });
  root.addEventListener("pointerleave", function () { hovered = false; schedule(DWELL_MS); });
  root.addEventListener("focusin", function () { hovered = true; clearTimeout(timer); timer = 0; });
  root.addEventListener("focusout", function () { hovered = false; schedule(DWELL_MS); });
  opts.forEach(function (o, i) {
    o.addEventListener("click", function () { userTook = performance.now(); select(i); });
    o.addEventListener("keydown", function (e) {
      var n = opts.length, j = -1;
      if (e.key === "ArrowRight" || e.key === "ArrowDown") j = (i + 1) % n;
      if (e.key === "ArrowLeft" || e.key === "ArrowUp") j = (i + n - 1) % n;
      if (e.key === "Home") j = 0;
      if (e.key === "End") j = n - 1;
      if (j < 0) return;
      e.preventDefault(); userTook = performance.now(); select(j); opts[j].focus();
    });
  });
  window.addEventListener("resize", function () { measure(); px.t = geo[current][0]; pw.t = geo[current][1]; px.snap(); pw.snap(); draw(); });

  function start() {
    measure();
    px.x = px.t = geo[0][0]; pw.x = pw.t = geo[0][1];
    allRows().forEach(function (r) { r.lastValue = r.bar.x * 100; });
    root.classList.add("is-live");
    draw();
  }
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(start); else start();
})();
