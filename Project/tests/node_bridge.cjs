const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const { EventEmitter } = require('node:events');
const source = fs.readFileSync(path.join(__dirname, '../Max MIDI Effect/W1_Hit/w1_hit.js'), 'utf8');

function harness(installed = true, frozen = false) {
  const handlers = {}, outlets = [], children = [], calls = [];
  const api = { post() {}, outlet: (message) => outlets.push(message), addHandler: (name, fn) => handlers[name] = fn };
  vm.runInNewContext(source, {
    setTimeout, clearTimeout,
    __dirname: '/User Library/Max MIDI Effect/W1_Hit',
    process: { platform: 'darwin', env: {}, cwd: () => '/unrelated' },
    require(name) {
      if (name === 'max-api') return api;
      if (name === 'path') return path;
      if (name === 'fs') return { existsSync: (p) => p.includes('/runtime/') ? frozen : (!p.includes('.venv') || installed) };
      if (name === 'child_process') return { spawn(command, args, options) {
        calls.push({ command, args, options });
        const child = new EventEmitter(); child.stdout = new EventEmitter(); child.stderr = new EventEmitter();
        child.kill = () => { child.killed = true; }; children.push(child); return child;
      }};
      throw Error(name);
    },
  });
  return { handlers, outlets, children, calls };
}

(async () => {
  const h = harness();
  const running = h.handlers.bang();
  await h.handlers.bang();
  assert.equal(h.children.length, 1, 'double click must not start two generators');
  h.children[0].stdout.emit('data', JSON.stringify({ hit: Array(128).fill(1), vel: Array(128).fill(100) }));
  h.children[0].emit('close', 0);
  await running;
  assert.equal(h.outlets.filter((x) => x[1] === 'replace_lane').length, 1);

  assert.ok(h.calls[0].args.includes('--source_only'));
  const changes = harness();
  const start = changes.handlers.bang();
  const original = { hit: Array(128).fill(1), vel: Array(128).fill(90) };
  const finish = (index, rhythm) => {
    changes.children[index].stdout.emit('data', JSON.stringify(rhythm));
    changes.children[index].emit('close', 0);
  };
  finish(0, original);
  await start;
  const settle = () => new Promise(resolve => setTimeout(resolve, 230));
  changes.handlers.temperature(0.7);
  changes.handlers.fill_depth(4);
  await settle();
  assert.equal(changes.calls.length, 1);
  changes.handlers.variation(0.1);
  changes.handlers.variation(0.5);
  changes.handlers.temperature(0.6);
  await settle();
  assert.equal(changes.calls.length, 2);
  const busy = () => changes.outlets.filter(x => x[0] === 'busy').at(-1)[1];
  assert.equal(busy(), 1);
  const args = changes.calls[1].args;
  assert.equal(args.includes('--source_only'), false);
  assert.equal(args[args.indexOf('--seed_velocities') + 1], JSON.stringify(original.vel));
  finish(1, { ...original, vel: Array(128).fill(80) });
  await Promise.resolve();
  assert.equal(busy(), 0);
  changes.handlers.fill_depth(5);
  await settle();
  assert.equal(changes.calls[2].args.at(-1), JSON.stringify(original.vel));
  changes.handlers.variation(0);
  assert.ok(changes.children[2].killed);
  assert.equal(busy(), 0);
  finish(2, { ...original, vel: Array(128).fill(70) });
  await Promise.resolve();
  assert.equal(changes.outlets.filter(x => x[0] === 'hitvel').at(-1)[1], JSON.stringify(original));
  changes.handlers.variation(0.4);
  await settle();
  assert.equal(busy(), 1);
  const another = changes.handlers.bang();
  assert.equal(busy(), 0);
  assert.ok(changes.children[3].killed);
  finish(4, { ...original, vel: Array(128).fill(60) });
  await another;
  finish(3, original);
  await Promise.resolve();
  assert.equal(JSON.parse(changes.outlets.filter(x => x[0] === 'hitvel').at(-1)[1]).vel[0], 60);
  assert.ok(changes.calls[4].args.includes('--source_only'));

  const raw = harness();
  const events = [
    { start_time: 0.025, duration: 0.02, velocity: 73 },
    { start_time: 0.075, duration: 0.04, velocity: 99 },
  ];
  events.push(...events.map(note => ({ ...note, start_time: note.start_time + 1 })));
  const sample = { ...original, raw: events };
  const load = raw.handlers.bang();
  raw.children[0].stdout.emit('data', JSON.stringify(sample));
  raw.children[0].emit('close', 0);
  await load;
  const lastNotes = () => JSON.parse(raw.outlets.filter(x => x[1] === 'replace_lane').at(-1).at(-1)).notes;
  const cleaned = lastNotes();
  raw.handlers.variation(0.5);
  raw.handlers.raw(1);
  raw.handlers.variation(0.8);
  raw.handlers.temperature(0.5);
  raw.handlers.fill_depth(3);
  await settle();
  assert.equal(raw.children.length, 1);
  assert.deepEqual(lastNotes(), events.map(note => ({ ...note, pitch: 36, mute: 0 })));
  raw.handlers.raw(0);
  assert.deepEqual(lastNotes(), cleaned);
  assert.equal(raw.children.length, 1);

  const sparse = harness();
  const sparseRun = sparse.handlers.bang();
  sparse.children[0].stdout.emit('data', JSON.stringify({
    hit: Array.from({length:128}, (_, i) => Number(i < 3)), vel: original.vel,
  }));
  sparse.children[0].emit('close', 0);
  await sparseRun;
  assert.ok(!sparse.outlets.some(x => x[1] === 'replace_lane'));

  const invalid = h.handlers.bang();
  h.children[1].stdout.emit('data', '{"hit":[1],"vel":[500]}'); h.children[1].emit('close', 0);
  await invalid;
  assert.equal(h.outlets.filter((x) => x[1] === 'replace_lane').length, 1, 'bad output must not delete clip notes');
  const retry = h.handlers.bang(); h.children[2].emit('error', Error('failed')); await retry;
  assert.equal(h.children.length, 3, 'lock must clear after error');

  const packaged = harness(false, true);
  const packagedRun = packaged.handlers.bang();
  assert.ok(packaged.calls[0].command.endsWith('/runtime/w1-hit-inference/w1-hit-inference'));
  assert.equal(packaged.calls[0].args[0], '--midi_dir');
  assert.equal(packaged.calls[0].options.env.W1_HIT_DEVICE_ROOT, '/User Library/Max MIDI Effect/W1_Hit');
  packaged.children[0].emit('error', Error('smoke check')); await packagedRun;
  const setup = harness(false);
  assert.equal(setup.calls.length, 0, 'loading must not install software');
  setup.handlers.install_deps();
  assert.equal(setup.calls[0].command, '/bin/bash');
  assert.equal(setup.calls[0].args[0], '/User Library/Max MIDI Effect/W1_Hit/install/install_mac.command');
  assert.equal(setup.calls[0].options.shell, undefined, 'path with spaces must remain a single argument');
  setup.children[0].emit('error', Error('failed'));
  setup.handlers.install_deps();
  assert.equal(setup.calls.length, 2, 'installation must be retryable after spawn error');
  // Exercise the actual Max JS and Node handlers together. Simulate Live's
  // note notifications, including IDs changing when a step is redone.
  const live = harness();
  const bridge = fs.readFileSync(path.join(__dirname, '../Max MIDI Effect/W1_Hit/clipcmd_to_live.js'), 'utf8');
  let clipId = 1, notes = [], writes = 0, noteId = 1, cursor = 0;
  const context = {
    post: console.log,
    Task: function() { this.cancel = this.schedule = () => {}; },
    LiveAPI: function() {
      this.id = clipId;
      this.get = () => [1];
      this.call = (op, pitch, count, start, duration) => {
        if (op === 'get_notes_extended') {
          assert.deepEqual([count, start, duration], [1, 0, 9999]);
          return JSON.stringify({ notes: notes.filter(n => n.pitch === pitch) });
        }
        writes++;
        if (op === 'remove_notes_extended') notes = notes.filter(n => n.pitch !== pitch);
        else if (op === 'add_new_notes') notes.push(...pitch.notes.map(n => ({...n, note_id: noteId++})));
        else throw Error(op);
      };
    },
    outlet(index, name, token) { live.handlers[name](token); },
  };
  vm.runInNewContext(bridge, context);
  function flush() {
    while (cursor < live.outlets.length) {
      const [route, command, ...args] = live.outlets[cursor++];
      if (route === 'clipcmd') context[command](...args);
    }
  }
  async function choose(velocity, offset) {
    const ready = live.handlers.bang();
    flush();
    const child = live.children.at(-1);
    child.stdout.emit('data', JSON.stringify({
      ...original, vel: Array(128).fill(velocity),
      raw: [0, 1, 2, 3].map(i => ({start_time:offset + i, duration:0.1, velocity})),
    }));
    child.emit('close', 0);
    await ready;
    flush();
    return notes.slice();
  }
  function navigate(to) {
    const before = writes;
    notes = to.slice();
    context.reconcile();
    flush();
    assert.equal(writes, before, 'navigation must preserve the redo stack');
  }
  const first = await choose(91, 0.01);
  const second = await choose(92, 0.02);
  live.handlers.variation(0.4);
  await settle();
  const pending = live.children.at(-1);
  navigate(first);
  assert.ok(pending.killed);
  pending.emit('close', 1);
  await Promise.resolve();
  navigate(second.map(n => ({...n, note_id:noteId++})));
  live.handlers.raw(1);
  flush();
  assert.equal(notes[0].start_time, 0.02, 'redo restored second raw source');
  const rawSecond = notes.slice();
  navigate(first);
  live.handlers.raw(1);
  flush();
  assert.equal(notes[0].start_time, 0.01, 'undo restored first raw source');
  navigate(rawSecond);
  live.handlers.raw(0);
  flush();
  assert.equal(notes[0].velocity, 92);
  navigate(first);
  live.handlers.variation(0.35);
  await settle();
  assert.equal(JSON.parse(live.calls.at(-1).args.at(-1))[0], 91);
  const edit = live.children.at(-1);
  edit.stdout.emit('data', JSON.stringify(original));
  edit.emit('close', 0);
  await Promise.resolve();
  flush();
  const edited = notes.slice();
  navigate(first);
  navigate(edited);
  assert.equal(live.outlets.filter(x => x[0] === 'sync_controls').at(-1)[2], 0.35);
  live.handlers.variation(0);
  flush();
  assert.equal(notes[0].velocity, 91, 'variation restores the original seed');
  const manual = notes.map(n => ({ ...n, velocity: 13 }));
  navigate(manual);
  live.handlers.variation(0.55);
  await settle();
  assert.equal(JSON.parse(live.calls.at(-1).args.at(-1))[0], 91);
  const afterManual = live.children.at(-1);
  notes[0].velocity = 14; // A second edit before the observer runs.
  afterManual.stdout.emit('data', JSON.stringify(original));
  afterManual.emit('close', 0);
  await Promise.resolve();
  flush();
  assert.equal(notes[0].velocity, 90, 'variation replaces manual edits');
  navigate([]);
  live.handlers.variation(0);
  flush();
  assert.equal(notes[0].velocity, 91, 'zero restores the seed after clearing the lane');
  const beforeManual = writes;
  notes[0].velocity = 13;
  live.handlers.raw(1);
  flush();
  assert.equal(writes, beforeManual, 'manual edits survive even before notification');
  navigate(first);
  clipId = 2;
  navigate(first);
  live.handlers.raw(1);
  flush();
  assert.equal(writes, beforeManual, 'identical clip on another track has no seed');
  clipId = 1;
  navigate(second);
  await choose(91, 0.03);
  navigate(first.map(n => ({...n, note_id:noteId++})));
  const ambiguous = writes;
  live.handlers.raw(1);
  flush();
  assert.equal(writes, ambiguous, 'ambiguous matches cannot overwrite the clip');
  console.log('Node bridge regression checks passed');
})().catch((error) => { console.error(error); process.exitCode = 1; });
