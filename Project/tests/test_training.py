"""Run with the training Python. Installer-only environments need no ML dependencies."""
from contextlib import nullcontext, redirect_stdout
from importlib.util import find_spec
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

HAVE_ML = all(find_spec(name) for name in ("numpy", "mido", "torch"))
if HAVE_ML:
    import mido
    import numpy as np
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "HitGenerator"))
    import train
    from audition import audition
    from hit_generator import sample_variation
    from inference import load_model, midi_file_to_multi_pitch_grids
    from midi_export import MidiExportConfig, export_single_voice_steps_to_midi
    from objective import edit_average_precision, loss_per_lane, make_probes
    from rhythm_data import RhythmSet, read_corpus, rhythm_key, split_corpus


def example(index):
    # A repeated pulse and a small change in one bar.
    lane = np.zeros(128, dtype=np.uint8)
    lane[::4] = 88
    lane[0] = 112
    lane[16 + index % 16] = 0 if index % 4 == 0 else 57
    return lane


@unittest.skipUnless(HAVE_ML, "Training environment required")
class TrainingTests(unittest.TestCase):
    def test_device_and_training_share_timing_and_sparse_filter(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "sub"
            folder.mkdir()
            path = folder / "input.MIDI"
            m = mido.MidiFile(ticks_per_beat=481)
            track = m.add_track()
            # Just before a beat, then on the beat, with the stronger accent first.
            for tick, pitch, vel in [(477, 36, 111), (4, 36, 79), (0, 42, 58), (481*31, 42, 110)]:
                track.append(mido.Message("note_on", note=pitch, velocity=vel, time=tick))
            m.save(path)
            (folder / "broken.mid").write_bytes(b"not MIDI")
            rows = read_corpus([tmp])
            self.assertEqual(rows[0].shape, (2, 128))
            self.assertEqual(rows[0][:, 4].tolist(), [111, 58])
            self.assertEqual(int(rows[0].sum()), 169)
            self.assertFalse(read_corpus([tmp], minimum=2))
            old, _ = midi_file_to_multi_pitch_grids(path)[36]
            self.assertEqual(int(old.sum()), 2)
            _, new = midi_file_to_multi_pitch_grids(path, nearest=True)[36]
            np.testing.assert_array_equal(rows[0][0], np.rint(new.numpy() * 127))

    def test_holdouts_exclude_rotations_shared_voices_and_duplicate_files(self):
        files = [np.stack((example(i), example(i + 1))) for i in range(0, 16, 2)]
        files.append(np.roll(files[0] // 2, 16, axis=1))
        files.append(np.stack((files[0][0], files[1][1])))
        # Tag the source in velocity, which the rhythm signature ignores.
        for tag, file in enumerate(files, start=1):
            file[:, 0] = tag
        sets = split_corpus(files, 5)
        keys = [{rhythm_key(v) for v in data.lanes} for data in sets.values()]
        self.assertEqual(sum(map(len, keys)), len(set.union(*keys)))
        self.assertEqual(rhythm_key(files[0][0]), rhythm_key(files[-2][0]))
        sources = [set(data.lanes[:, 0]) for data in sets.values()]
        self.assertEqual(sum(map(len, sources)), len(set.union(*sources)))
        self.assertEqual([s.fingerprint for s in sets.values()],
                         [s.fingerprint for s in split_corpus(files, 5).values()])

    def test_rewrite_uses_real_alternate_bars_and_infilling_keeps_context(self):
        data = RhythmSet(np.stack([example(i) for i in range(16)]))
        a, b = make_probes(data, 3), make_probes(data, 3)
        for task in a:
            self.assertTrue(torch.equal(a[task], b[task]))
            hit, vel, mode, target, accent = a[task].unbind(1)
            self.assertTrue(torch.equal(hit > 0, vel > 0))
            self.assertTrue(torch.equal(hit[mode == 0], target[mode == 0]))
            self.assertTrue(torch.equal(vel[mode == 0], accent[mode == 0]))
            if task == "mask":
                self.assertFalse(hit[mode == 1].any())
            else:
                self.assertTrue(((hit != target).sum(1) > 0).all())
                for inputs, original in zip(vel.view(-1, 8, 16), accent.view(-1, 8, 16)):
                    for bar in inputs:
                        self.assertTrue((bar == original).all(1).any())
                oracle = (2 * target - 1) * 9
                self.assertTrue((edit_average_precision(oracle, a[task]) == 1).all())

    def test_loss_trains_hit_accent_and_spread_heads_on_editable_steps_only(self):
        data = RhythmSet(np.stack([example(1), example(2)]))
        batch = make_probes(data, 5)["rewrite"]
        out = {key: torch.zeros_like(batch[:, 0], requires_grad=True)
               for key in ("hit_logits", "vel_mu", "vel_log_sigma")}
        loss_per_lane(out, batch).mean().backward()
        for name, value in out.items():
            self.assertTrue(torch.isfinite(value.grad).all())
            self.assertTrue(value.grad.abs().sum() > 0)
            self.assertFalse(value.grad[batch[:, 2] == 0].any())
            if name != "hit_logits":
                self.assertFalse(value.grad[batch[:, 3] == 0].any())

    def test_sampler_preserves_anchors_and_unedited_accents_across_densities(self):
        torch.manual_seed(2)
        model = train.new_model(dict(hidden=8, dilations=(1, 2)))
        for count in (1, 3, 16, 48, 127, 128):
            hit = torch.zeros(128)
            hit[torch.randperm(128)[:count]] = 1
            vel = torch.linspace(0.2, 1.0, 128) * hit
            previous = 0
            for amount in (0, 0.1, 0.3, 0.7, 1):
                out, accent = sample_variation(model, hit, vel, edit_fraction=amount)
                self.assertTrue(out[vel.argmax()])
                self.assertTrue(torch.equal(out > 0, accent > 0))
                self.assertTrue((accent <= 1).all())
                self.assertTrue(torch.equal(accent[hit == out], vel[hit == out]))
                changes = int((out != hit).sum())
                self.assertGreaterEqual(changes, previous)
                self.assertEqual(changes > 0, amount > 0)
                previous = changes

    def test_cpu_training_resume_inference_and_audition(self):
        with TemporaryDirectory() as tmp, patch.dict(train.MODEL, hidden=8, dilations=(1, 2)), \
                redirect_stdout(io.StringIO()):
            root = Path(tmp)
            midi = root / "MIDI"
            for i in range(16):
                v = example(i)
                export_single_voice_steps_to_midi(v > 0, v / 127, str(midi), MidiExportConfig(), str(i))
            with patch("train.stay_awake", return_value=nullcontext()):
                run = train.train(midi_dirs=[midi], device="cpu", output=root / "run", epochs=1)
                train.train(device="cpu", resume=run, epochs=2)
                baseline = train.train(midi_dirs=[midi], device="cpu", output=root / "fresh", epochs=2)
            history = json.loads((run / "metrics.json").read_text())["history"]
            self.assertEqual(len(history), 2)
            self.assertEqual(history, json.loads((baseline / "metrics.json").read_text())["history"])
            self.assertEqual(load_model(run / "best.pt").variation_version, 2)
            folder = audition(run, midi / "1.mid")
            self.assertEqual(len(list(folder.glob("*.mid"))), 4)
            for path in folder.glob("*.mid"):
                clip = mido.MidiFile(path)
                self.assertEqual(sum(m.time for m in clip.tracks[0]), clip.ticks_per_beat * 32)
            (midi / "2.mid").unlink()
            with self.assertRaisesRegex(ValueError, "split changed"):
                train.train(device="cpu", resume=run, epochs=3)
