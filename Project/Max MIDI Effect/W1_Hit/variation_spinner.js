// Transparent, click-through overlay on the Next Rhythm ring.
inlets = 1;
outlets = 0;
mgraphics.init();
mgraphics.relative_coords = 0;
mgraphics.autofill = 0;

var running = false;
var phase = 0;
var timer = new Task(advance, this);
timer.interval = 75;

function msg_int(value) {
    running = Boolean(value);
    timer.cancel();
    phase = 0;
    if (running) timer.repeat();
    mgraphics.redraw();
}

function advance() {
    phase = (phase + 1) % 12;
    mgraphics.redraw();
}

function paint() {
    if (!running) return;
    var g = mgraphics;
    var radius = g.size[0] / 2;
    g.translate(radius, radius);
    for (var i = 0; i < 12; i++) {
        var angle = (phase - i) * Math.PI / 6;
        var x = radius * 0.72 * Math.sin(angle);
        var y = -radius * 0.72 * Math.cos(angle);
        var opacity = 1 - i / 13;
        g.set_source_rgba(0.03, 0.10, 0.15, opacity);
        g.ellipse(x - 2.6, y - 2.6, 5.2, 5.2);
        g.fill();
        g.set_source_rgba(0, 0.93, 1, opacity);
        g.ellipse(x - 1.8, y - 1.8, 3.6, 3.6);
        g.fill();
    }
}

function notifydeleted() {
    timer.cancel();
}
