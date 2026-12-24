/* The film of the home page (overrides/home.html).
 *
 * An H.264 file has no transparency, so the video holds the premultiplied color in
 * its upper half and the opacity in its lower half (tools/showcase/encode.py), and a WebGL
 * canvas puts them together over the page. A still picture stands in its place until the first
 * frame is drawn, without WebGL, with reduced data usage, and with
 * `prefers-reduced-motion: reduce` until the reader presses play. The film stops while it is
 * out of view. A change of the color scheme continues at the same time in the other film. The
 * list beside it marks the detector whose grasp is executed, and a click starts its turn. */
(function () {
  "use strict";
  var reduce = window.matchMedia("(prefers-reduced-motion: reduce)");
  function scheme() { return document.body.getAttribute("data-md-color-scheme") === "slate" ? "dark" : "light"; }
  function onScheme(run) {
    var last = scheme();
    new MutationObserver(function () { var now = scheme(); if (now !== last) { last = now; run(now); } })
      .observe(document.body, { attributes: true, attributeFilter: ["data-md-color-scheme"] });
  }

  /* ------------------------------------------------------------------ film */
  var VERTEX = "attribute vec2 p;varying vec2 t;void main(){t=p*.5+.5;gl_Position=vec4(p,0.,1.);}";
  var FRAGMENT = "precision mediump float;varying vec2 t;uniform sampler2D v;uniform float e;void main(){" +
    "float y=clamp(t.y,e,1.-e)*.5;" +
    "float a=clamp((texture2D(v,vec2(t.x,y)).g-.012)/.98,0.,1.);" +
    "gl_FragColor=vec4(min(texture2D(v,vec2(t.x,y+.5)).rgb,vec3(a)),a);}";

  function program(gl) {
    var made = gl.createProgram();
    [[gl.VERTEX_SHADER, VERTEX], [gl.FRAGMENT_SHADER, FRAGMENT]].forEach(function (part) {
      var shader = gl.createShader(part[0]);
      gl.shaderSource(shader, part[1]); gl.compileShader(shader); gl.attachShader(made, shader);
    });
    gl.linkProgram(made);
    return gl.getProgramParameter(made, gl.LINK_STATUS) ? made : null;
  }

  function film(root) {
    var canvas = root.querySelector("canvas"), button = root.querySelector(".gp-film__toggle");
    var saver = navigator.connection && navigator.connection.saveData;
    var gl = !saver && canvas.getContext("webgl", { alpha: true, premultipliedAlpha: true, antialias: false });
    var shader = gl && program(gl);
    if (!shader) return;
    gl.useProgram(shader);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
    var place = gl.getAttribLocation(shader, "p");
    gl.enableVertexAttribArray(place);
    gl.vertexAttribPointer(place, 2, gl.FLOAT, false, 0, 0);
    gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
    [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR],
     [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]
      .forEach(function (rule) { gl.texParameteri(gl.TEXTURE_2D, rule[0], rule[1]); });
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);

    var video = document.createElement("video");
    video.muted = true; video.loop = true; video.playsInline = true; video.preload = "auto";
    video.setAttribute("muted", ""); video.setAttribute("playsinline", "");
    var turns = Array.prototype.slice.call(root.querySelectorAll("[data-at]"));
    var starts = turns.map(function (turn) { return parseFloat(turn.getAttribute("data-at")); });
    var marked = -1;
    function mark(at) {
      var now = 0;
      starts.forEach(function (start, k) { if (at >= start - 0.02) now = k; });
      if (now === marked) return;
      marked = now;
      turns.forEach(function (turn, k) {
        if (k === now) turn.setAttribute("aria-current", "true"); else turn.removeAttribute("aria-current");
      });
    }
    var visible = false, wanted = !reduce.matches, loaded = false, time = parseFloat(root.getAttribute("data-start")) || 0;

    function draw() {
      if (video.readyState < 2 || gl.isContextLost()) return;
      if (canvas.width !== video.videoWidth) {
        canvas.width = video.videoWidth; canvas.height = video.videoHeight / 2;
        gl.viewport(0, 0, canvas.width, canvas.height);
        gl.uniform1f(gl.getUniformLocation(shader, "e"), 1 / canvas.height);
      }
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, video);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      mark(video.currentTime);
      if (!root.classList.contains("is-live")) {
        var still = root.querySelector("img[alt]");
        canvas.removeAttribute("aria-hidden");
        canvas.setAttribute("role", "img");
        canvas.setAttribute("aria-label", still ? still.alt : "");
        root.classList.add("is-live");
      }
    }
    var next = video.requestVideoFrameCallback
      ? function (run) { video.requestVideoFrameCallback(run); }
      : function (run) { requestAnimationFrame(run); };
    var looping = false;
    function loop() {
      looping = false;
      draw();
      if (!video.paused) { looping = true; next(loop); }
    }
    function load() {
      loaded = true;
      root.classList.remove("is-live");
      var phone = window.matchMedia("(max-width: 44.9375em)").matches;
      video.src = root.getAttribute("data-" + scheme() + (phone ? "-small" : ""));
      video.addEventListener("loadedmetadata", function () { video.currentTime = time; }, { once: true });
      video.load();
    }
    function update() {
      var play = wanted && visible && !document.hidden;
      root.classList.toggle("is-paused", !wanted);
      button.setAttribute("aria-label", wanted ? "Pause the film" : "Play the film");
      if (play) {
        if (!loaded) load();
        var started = video.play();
        if (started) started.catch(function () { if (!visible || document.hidden) return; wanted = false; update(); });
      } else video.pause();
    }
    video.addEventListener("play", function () { if (!looping) { looping = true; next(loop); } });
    canvas.addEventListener("webglcontextlost", function () { root.classList.remove("is-live"); wanted = false; button.hidden = true; enable(false); mark(0); video.pause(); });
    button.hidden = false;
    button.addEventListener("click", function () { wanted = !wanted; update(); });
    function enable(on) { turns.forEach(function (turn) { turn.disabled = !on; }); }
    enable(true);
    turns.forEach(function (turn, k) {
      turn.addEventListener("click", function () {
        time = starts[k] + 0.01;
        if (loaded && video.readyState) video.currentTime = time;
        mark(time);
        wanted = true;
        update();
      });
    });
    document.addEventListener("visibilitychange", update);
    reduce.addEventListener("change", function () { wanted = !reduce.matches; update(); });
    onScheme(function () { if (loaded) { time = video.currentTime; load(); update(); } });
    new IntersectionObserver(function (seen) { visible = seen[seen.length - 1].isIntersecting; update(); }, { threshold: 0.15 }).observe(root);
  }

  document.querySelectorAll("[data-gp-film]").forEach(film);
})();
