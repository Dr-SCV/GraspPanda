/* Two maps of one view with a border that a slider moves (tools/make_reproduction_pages.py,
 * .gp-wipe in docs/stylesheets/extra.css). Without this script the border stands in the middle. */
document.querySelectorAll("[data-gp-wipe]").forEach(function (root) {
  "use strict";
  var range = document.createElement("input");
  range.type = "range"; range.min = 0; range.max = 100; range.step = 1; range.value = 50;
  range.setAttribute("aria-label", "Share of the sensor depth in the picture");
  function show() {
    root.style.setProperty("--gp-wipe", range.value + "%");
    range.setAttribute("aria-valuetext", range.value + " percent");
  }
  range.addEventListener("input", show);
  show();
  root.appendChild(range);
});
