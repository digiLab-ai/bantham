/* Bantham docs: the read-out on the home page figure. The figure is complete without it. */
(function () {
  function clock(seconds) {
    var a = Math.abs(Math.round(seconds)), m = Math.floor(a / 60), s = a % 60;
    var text = (m ? m + " min" : "") + (m && s ? " " : "") + (s || !m ? s + " s" : "");
    return (seconds > 0 ? "+" : seconds < 0 ? "−" : "") + text;
  }
  document.querySelectorAll(".bn-plot__area[data-plot]").forEach(function (area) {
    var d = JSON.parse(area.getAttribute("data-plot"));
    var cursor = area.querySelector(".bn-plot__cursor"), read = area.querySelector(".bn-plot__read");
    if (!cursor || !read) return;
    function show(event) {
      var box = area.getBoundingClientRect();
      var x = Math.min(Math.max((event.clientX - box.left) / box.width, 0), 1);
      var k = Math.floor((d.t0 + x * (d.t1 - d.t0)) / d.step);          // the 10-second step under the pointer
      k = Math.max(-d.ctx.length, Math.min(d.by.length - 1, k));
      cursor.style.left = (100 * ((k + 0.5) * d.step - d.t0)) / (d.t1 - d.t0) + "%";
      if (k < 0) {
        read.textContent = clock(k * d.step) + " · measured " + d.ctx[d.ctx.length + k].toLocaleString("en") + " °R";
      } else {
        var crossed = Math.round(d.by[k] * d.n);
        read.textContent = "by " + clock((k + 1) * d.step) + " · " + crossed + " of " + d.n + " paths have crossed · engine at " + d.truth[k].toLocaleString("en") + " °R";
      }
      cursor.hidden = false;
      read.hidden = false;
    }
    function hide() {
      cursor.hidden = true;
      read.hidden = true;
    }
    area.addEventListener("pointermove", show);
    area.addEventListener("pointerdown", show);
    area.addEventListener("pointerleave", hide);
  });
})();
