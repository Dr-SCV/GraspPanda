/* A picture and the list that chooses it: the task families of the home page
 * (tools/make_home_page.py) and the detectors of the leaderboard page
 * (tools/make_benchmark_pages.py). A radio group chooses the picture, which fades in over the
 * last one, and the line of the choice. Without this script the first picture stands. */
document.querySelectorAll("[data-gp-scene]").forEach(function (root) {
  "use strict";
  var reduce = window.matchMedia("(prefers-reduced-motion: reduce)");
  var stage = root.querySelector("[data-gp-stage]");
  var choices = Array.prototype.slice.call(root.querySelectorAll("[role=radio]"));
  var lines = Array.prototype.slice.call(root.querySelectorAll("[data-gp-line]"));
  var base = stage.getAttribute("data-base");
  var current = 0, turn = 0;
  function scheme() { return document.body.getAttribute("data-md-color-scheme") === "slate" ? "dark" : "light"; }
  function source(i) { return base + choices[i].getAttribute("data-key") + "-" + scheme() + ".webp"; }
  function show(i, focus) {
    var mine = ++turn, first = stage.querySelector("img");
    current = i;
    choices.forEach(function (c, k) { c.setAttribute("aria-checked", k === i ? "true" : "false"); c.tabIndex = k === i ? 0 : -1; });
    lines.forEach(function (line, k) { line.classList.toggle("is-shown", k === i); });
    if (focus) choices[i].focus();
    var image = new Image();
    image.width = first.width; image.height = first.height; image.src = source(i);
    image.alt = choices[i].getAttribute("data-alt");
    (image.decode ? image.decode() : Promise.resolve()).catch(function () {}).then(function () {
      if (mine !== turn) return;
      var old = Array.prototype.slice.call(stage.children);
      stage.appendChild(image);
      if (reduce.matches || !image.animate) { old.forEach(function (el) { el.remove(); }); return; }
      image.animate([{ opacity: 0 }, { opacity: 1 }], { duration: 220, easing: "cubic-bezier(0.22, 1, 0.36, 1)" });
      old.forEach(function (el) {
        var fade = el.animate([{ opacity: 1 }, { opacity: 0 }], { duration: 220, easing: "linear", fill: "forwards" });
        fade.onfinish = function () { el.remove(); };
      });
    });
  }
  choices.forEach(function (choice, i) {
    choice.addEventListener("click", function () { if (i !== current) show(i); });
    choice.addEventListener("pointerenter", function () { new Image().src = source(i); });
    choice.addEventListener("keydown", function (e) {
      var n = choices.length, to = { ArrowRight: i + 1, ArrowDown: i + 1, ArrowLeft: i - 1, ArrowUp: i - 1, Home: 0, End: n - 1 }[e.key];
      if (to === undefined) return;
      e.preventDefault(); show((to + n) % n, true);
    });
  });
  root.classList.add("is-live");
  new MutationObserver(function () { show(current); }).observe(document.body, { attributes: true, attributeFilter: ["data-md-color-scheme"] });
});
