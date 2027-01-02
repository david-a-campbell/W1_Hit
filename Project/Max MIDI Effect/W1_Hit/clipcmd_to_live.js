// Max JS runs on Live's side of the asynchronous Node bridge.
// Observers only read notes. Only explicit device commands can write them.
autowatch = 1;
outlets = 1;

var history = [];
var pitch = 36;
var active = null;
var pending = null;
var viewObserver = null;
var noteObserver = null;
var refresh = new Task(reconcile, this);

function changed() {
    // A lane replacement can generate separate remove and add notifications.
    refresh.cancel();
    refresh.schedule(25);
}

function snapshot() {
    var clip = new LiveAPI("live_set view detail_clip");
    var id = Number(clip.id);
    if (!id || !Number(clip.get("is_midi_clip"))) return null;
    var result = clip.call("get_notes_extended", pitch, 1, 0, 9999);
    if (result instanceof Array && result[0] === "dictionary") {
        result = new Dict(result[1]).stringify();
    }
    if (!result || !result.notes) result = JSON.parse(String(result));
    if (!result || !Array.isArray(result.notes)) throw Error("Cannot read MIDI notes");
    var rows = result.notes.map(function(n) {
        return JSON.stringify([n.start_time, n.duration, n.velocity, n.mute,
            n.probability, n.velocity_deviation, n.release_velocity]);
    });
    return {clip: clip, lane: id + ":" + pitch, pattern: JSON.stringify(rows.sort()),
            ids: JSON.stringify(result.notes.map(function(n) { return n.note_id; }).sort())};
}

function same(a, b) {
    return a && b && a.lane === b.lane && a.pattern === b.pattern && a.ids === b.ids;
}

function match(state) {
    if (!state || state.pattern === "[]") return 0;
    var candidates = history.filter(function(entry) {
        return entry.lane === state.lane && entry.pattern === state.pattern;
    });
    var exact = candidates.filter(function(entry) { return entry.ids === state.ids; });
    // Live can assign new IDs on redo. Only fall back to unique content.
    if (exact.length) candidates = exact;
    if (!candidates.length) return 0;
    var latest = candidates[candidates.length - 1];
    for (var i = 0; i < candidates.length; i++) {
        if (candidates[i].source !== latest.source || candidates[i].raw !== latest.raw) return 0;
    }
    return latest.token;
}

function follow(state) {
    var id = state ? Number(state.clip.id) : 0;
    if (noteObserver && Number(noteObserver.id) === id && id) return;
    if (noteObserver) noteObserver.property = "";
    noteObserver = null;
    if (id) {
        noteObserver = new LiveAPI(changed, "id " + id);
        noteObserver.property = "notes";
    }
}

function manualEdit(state) {
    // Keep the selected source across piano-roll edits, including an empty lane.
    // A recognized history entry belongs to Undo/Redo and takes precedence.
    return active && active.token && state && active.lane === state.lane && !match(state);
}

function restore(state) {
    active = state;
    pending = null;
    var token = match(state);
    if (state) state.token = token;
    outlet(0, "restore_seed", token);
}

function reconcile() {
    try {
        var state = snapshot();
        follow(state);
        if (same(active, state) || (!state && !active)) return;
        if (manualEdit(state)) {
            state.token = active.token;
            state.edited = true;
            active = state;
            return;
        }
        restore(state);
    } catch (error) {
        restore(null);
        post("[w1_hit] " + error + "\n");
    }
}

function select_pitch(value) {
    pitch = Number(value);
    reconcile();
}

function begin_source(token, value) {
    pitch = Number(value);
    try {
        if (!viewObserver) {
            viewObserver = new LiveAPI(changed, "live_set view");
            viewObserver.property = "detail_clip";
        }
        var state = snapshot();
        follow(state);
        if (!state) throw Error("Open a MIDI clip first.");
        if (!same(active, state)) active = state;
        pending = {token: token, before: state};
    } catch (error) {
        restore(null);
        post("[w1_hit] " + error + "\n");
    }
}

function replace_lane(token, source, raw, expected, value, payload) {
    try {
        var state = snapshot();
        var fresh = token === source;
        var allowed;
        if (fresh) {
            allowed = pending && pending.token === token && same(pending.before, state);
        } else {
            var unchanged = same(active, state);
            var edited = unchanged ? active.edited : manualEdit(state);
            if (edited && raw && active.token === expected) {
                // Reject a Raw toggle without losing the seed for the next variation.
                outlet(0, "restore_seed", active.token);
                return;
            }
            allowed = expected && active && active.token === expected && (unchanged || edited);
        }
        if (!allowed || pitch !== value) {
            restore(state);
            return;
        }
        var data = JSON.parse(payload);
        if (!Array.isArray(data.notes) || data.notes.some(function(n) { return n.pitch !== pitch; })) {
            throw Error("Invalid lane data");
        }
        pending = null;
        state.clip.call("remove_notes_extended", pitch, 1, 0, 9999);
        if (data.notes.length) state.clip.call("add_new_notes", data);
        var written = snapshot();
        if (!written || written.lane !== state.lane || (data.notes.length && written.pattern === "[]")) {
            throw Error("Could not verify the clip update");
        }
        written.token = token;
        active = written;
        history.push({lane: written.lane, pattern: written.pattern, ids: written.ids,
                      token: token, source: source, raw: raw});
        if (history.length > 96) history.shift();
    } catch (error) {
        restore(null);
        post("[w1_hit] " + error + "\n");
    }
}
