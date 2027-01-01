"""Make single-voice examples with the device's own MIDI reader."""
from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
RUNTIME = HERE.parent / "Max MIDI Effect" / "W1_Hit" / "w1_hit_infer"
sys.path.insert(0, str(RUNTIME))
from inference import midi_file_to_multi_pitch_grids

BARS, STEPS = 8, 16
LENGTH = BARS * STEPS


def read_corpus(roots, minimum=1):
    """Read each file once. Store just uint8 velocities, zero meaning rest."""
    paths = set()
    for root in roots:
        root = Path(root).expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError(root)
        paths.update(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in (".mid", ".midi"))
    if not paths:
        raise ValueError("No MIDI files found in the selected folders")
    files, skipped = [], []
    for path in sorted(paths):
        try:
            grids = midi_file_to_multi_pitch_grids(str(path), nearest=True)
        except (OSError, EOFError, ValueError, KeyError, IndexError) as exc:
            skipped.append(f"{path.name} ({type(exc).__name__})")
            continue
        lanes = [(v.numpy() * 127).round().astype(np.uint8) for _, v in grids.values()
                 if int(v.count_nonzero()) >= minimum]
        if lanes:
            files.append(np.stack(lanes))
    print(f"{len(files):,}/{len(paths):,} usable files, {sum(map(len, files)):,} lanes, "
          f"{len(skipped)} unreadable", flush=True)
    if skipped:
        print("Examples of unreadable files:", ", ".join(skipped[:5]))
    return files


def rhythm_key(lane):
    """Ignores velocity, pitch and whole-bar rotations (also used in training)."""
    packed = np.packbits(lane > 0).tobytes()
    return min(packed[i:] + packed[:i] for i in range(0, len(packed), 2))


def split_corpus(files, seed):
    # A file and any rhythmically identical copies stay together. Don't union
    # files by shared lanes: a common hi-hat could join most of the corpus.
    groups = defaultdict(list)
    for lanes in files:
        keys = tuple(rhythm_key(lane) for lane in lanes)
        groups[tuple(sorted(keys))].extend(zip(keys, lanes))
    if len(groups) < 3:
        raise ValueError("Training needs at least three rhythmically distinct MIDI files")
    order = sorted(groups)
    np.random.default_rng(seed).shuffle(order)
    holdout = max(1, round(len(order) * 0.1))
    splits = (order[:-2*holdout], order[-2*holdout:-holdout], order[-holdout:])
    result = {}
    seen = set()
    for name, subset in zip(("train", "validation", "test"), splits):
        # Never score a pattern seen in training, even in an unrelated file.
        # Keep velocity variants for training, deduplicate evaluation entirely.
        rows = []
        for group in subset:
            for key, lane in groups[group]:
                if key not in seen:
                    rows.append(lane)
                    if name != "train":
                        seen.add(key)
        seen.update(group_key for group in subset for group_key in group)
        if not rows:
            raise ValueError(f"No unique {name} lanes remain. Add more distinct MIDI files.")
        result[name] = RhythmSet(np.stack(rows))
    return result


@dataclass
class RhythmSet:
    lanes: np.ndarray

    def __post_init__(self):
        self.lanes = np.ascontiguousarray(self.lanes.reshape(-1, LENGTH))
        keys = [rhythm_key(lane) for lane in self.lanes]
        counts = Counter(keys)
        self.weights = np.array([counts[key] ** -0.5 for key in keys], dtype=np.float64)
        self.fingerprint = hashlib.sha256(self.lanes).hexdigest()
        # Keep only a small [N,8,8] lookup. Two bars must share at least
        # half of their combined hits, with one to four actual changes.
        h = (self.lanes > 0).reshape(-1, BARS, STEPS).astype(np.int16)
        shared = h @ h.transpose(0, 2, 1)
        count = h.sum(2, keepdims=True)
        union = count + count.transpose(0, 2, 1) - shared
        delta = union - shared
        self.related = (2 * shared >= union) & (delta >= 1) & (delta <= 4)
        self.paired = self.related.any(axis=(1, 2))

    def __len__(self):
        return len(self.lanes)

    def epoch_indices(self, rng):
        # Downweight ubiquitous identical grids without dropping their dynamics.
        # Patterns that occur only once are always included.
        keep = rng.random(len(self)) < self.weights
        idx = np.flatnonzero(keep)
        return rng.permutation(idx) if idx.size else rng.permutation(len(self))

    def batch(self, idx, rng, *, task="mix", augment=True):
        """Return [B,5,128] = seed hit, seed velocity, mode, target hit, target velocity."""
        n = len(idx)
        target = self.lanes[idx].astype(np.float32).reshape(n, BARS, STEPS) / 127
        if augment:
            # Scale the whole performance together so its accent contour survives.
            target *= rng.uniform(0.88, 1.08, (n, 1, 1))
            np.minimum(target, 1, out=target)
        seed = target.copy()
        mode = np.zeros_like(seed)

        # Alternate takes from within the same voice. In each selected bar the
        # network sees an actual sibling performance and predicts the original.
        # Unselected bars are always the uncorrupted context.
        paired = self.paired[idx].copy()
        if task == "mix":
            paired &= rng.random(n) < 0.7
        elif task == "mask":
            paired[:] = False
        elif task != "rewrite" or not paired.all():
            raise ValueError("Rewrite examples require related bars")
        valid = self.related[idx]
        ranks = np.where(valid.any(2), rng.random((n, BARS)), 2).argsort(1).argsort(1)
        chosen = paired[:, None] & valid.any(2) & (ranks < rng.integers(1, 5, (n, 1)))
        row, bar = np.where(chosen)
        donor = (valid[row, bar] * rng.random((len(row), BARS))).argmax(1)
        seed[row, bar] = target[row, donor]
        mode[row, bar] = -1

        # The second task is infilling at multiple scales, from scattered
        # sixteenths to contiguous beats, whole bars and phrase endings.
        blank = rng.random((n, LENGTH)) < rng.uniform(0.1, 0.6, (n, 1))
        width = rng.choice([4, 8, 16, 32], size=(n, 1))
        start = rng.integers(0, LENGTH // 4, (n, 1)) * 4
        start = np.where(rng.random((n, 1)) < 0.3, LENGTH - width, start)
        span = (np.arange(LENGTH) - start) % LENGTH < width
        blank = np.where(rng.random((n, 1)) < 0.5, span, blank)
        blank = blank.reshape(seed.shape) & ~paired[:, None, None]
        seed[blank] = 0
        mode[blank] = 1
        if augment:
            # Only rotate by whole two-bar phrases, never arbitrary steps.
            shift = rng.choice([0, 0, 0, 2, 4, 6], size=(n, 1))
            take = (np.arange(n)[:, None], (np.arange(BARS) + shift) % BARS)
            target, seed, mode = target[take], seed[take], mode[take]
        array = np.stack((seed > 0, seed, mode, target > 0, target), 1)
        return torch.from_numpy(array.reshape(n, 5, LENGTH))
