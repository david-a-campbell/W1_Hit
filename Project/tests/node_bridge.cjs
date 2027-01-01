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
  assert.equal(h.outlets.filter((x) => x[0] === 'clipcmd').length, 2);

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
  const args = changes.calls[1].args;
  assert.equal(args.includes('--source_only'), false);
  assert.equal(args[args.indexOf('--seed_velocities') + 1], JSON.stringify(original.vel));
  finish(1, { ...original, vel: Array(128).fill(80) });
  await Promise.resolve();
  changes.handlers.fill_depth(5);
  await settle();
  assert.equal(changes.calls[2].args.at(-1), JSON.stringify(original.vel));
  changes.handlers.variation(0);
  assert.ok(changes.children[2].killed);
  finish(2, { ...original, vel: Array(128).fill(70) });
  await Promise.resolve();
  assert.equal(changes.outlets.filter(x => x[0] === 'hitvel').at(-1)[1], JSON.stringify(original));
  changes.handlers.variation(0.4);
  await settle();
  const another = changes.handlers.bang();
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
  const sample = { ...original, raw: events };
  const load = raw.handlers.bang();
  raw.children[0].stdout.emit('data', JSON.stringify(sample));
  raw.children[0].emit('close', 0);
  await load;
  const lastNotes = () => JSON.parse(raw.outlets.filter(x => x[1] === 'add_new_notes').at(-1)[2]).notes;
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

  const invalid = h.handlers.bang();
  h.children[1].stdout.emit('data', '{"hit":[1],"vel":[500]}'); h.children[1].emit('close', 0);
  await invalid;
  assert.equal(h.outlets.filter((x) => x[0] === 'clipcmd').length, 2, 'bad output must not delete clip notes');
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
  console.log('Node bridge regression checks passed');
})().catch((error) => { console.error(error); process.exitCode = 1; });
