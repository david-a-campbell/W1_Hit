from __future__ import annotations

from collections import defaultdict, deque
import os
import sys
import json
import random
import argparse
import traceback
from zipfile import BadZipFile
from typing import Dict, List, Tuple

MIN_HITS = 4

# ---- make imports work no matter what cwd is ----
if getattr(sys, 'frozen', False):
    DEVICE_ROOT = os.environ.get('W1_HIT_DEVICE_ROOT') or str(__import__('pathlib').Path(sys.executable).resolve().parents[2])
    THIS_DIR = os.path.join(DEVICE_ROOT, 'w1_hit_infer')
else:
    THIS_DIR = os.path.dirname(os.path.abspath(__file__))
    DEVICE_ROOT = os.path.dirname(THIS_DIR)

if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)
if DEVICE_ROOT not in sys.path:
    sys.path.insert(0, DEVICE_ROOT)

from user_data import user_data_dir, user_midi_dir, seed_pool

# MIDI parsing (same quantization idea as training)
try:
    import mido
except Exception as e:
    mido = None
    _mido_err = e


def log(debug: bool, msg: str) -> None:
    if debug:
        print(f"[inference.py] {msg}", file=sys.stderr, flush=True)


def resolve_seed_cache_path() -> str:
    return str(user_data_dir() / 'seed_input_cache.pt')


def save_seed_input(path: str, hit: torch.Tensor, vel: torch.Tensor, meta: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    import torch
    torch.save({"hit": hit.cpu(), "vel": vel.cpu(), "meta": meta}, path)


def load_seed_input(path: str) -> tuple[torch.Tensor, torch.Tensor, dict] | None:
    if not os.path.exists(path):
        return None
    import torch
    obj = torch.load(path, map_location="cpu", weights_only=True)
    return obj["hit"].float(), obj["vel"].float(), obj.get("meta", {})

# ---------------------------
# Model loading
# ---------------------------

def find_first_pt_file(directory: str) -> str | None:
    if not os.path.isdir(directory):
        return None
    for filename in sorted(os.listdir(directory)):
        if filename.endswith(".pt"):
            return os.path.join(directory, filename)
    return None


def resolve_first_existing_dir(candidates: List[str]) -> str | None:
    for d in candidates:
        if os.path.isdir(d):
            return d
    return None


def load_first_model(device: str = "cpu", debug: bool = False) -> SingleVoiceTCN:
    # Try both layouts:
    # - cwd = patch dir: w1_hit_infer/Loader exists
    # - cwd = w1_hit_infer: Loader exists
    loader_dir = resolve_first_existing_dir([os.path.join(THIS_DIR, "Loader", "models")])

    if loader_dir is None:
        raise FileNotFoundError(
            "Could not find Loader directory. Tried: w1_hit_infer/Loader and Loader"
        )

    path = find_first_pt_file(loader_dir)
    if path is None:
        raise FileNotFoundError(f"No .pt file found in {loader_dir}")

    log(debug, f"Loading model from: {path}")
    return load_model(path, device)


def load_model(path, device="cpu") -> SingleVoiceTCN:
    import torch
    from hit_generator import SingleVoiceTCN
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint["model_config"]

    model = SingleVoiceTCN(**config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.variation_version = checkpoint.get("variation_version", 1)
    if model.variation_version not in (1, 2):
        raise ValueError("Unsupported W1 Hit variation model version")
    model.to(device)
    model.eval()
    return model


# ---------------------------
# MIDI -> multi-sample grids
# (each pitch = one sample)
# ---------------------------

def _collect_note_ons(mid: "mido.MidiFile") -> List[Tuple[int, int, int]]:
    """
    Returns list of (abs_ticks, pitch, velocity) for NOTE_ON velocity>0 across all tracks.
    """
    events = []
    abs_ticks = 0

    for msg in mido.merge_tracks(mid.tracks):
        abs_ticks += msg.time
        if msg.type == "note_on" and msg.velocity and msg.velocity > 0:
            events.append((abs_ticks, msg.note, msg.velocity))
    return events


def raw_lane(mid, pitch, end_beat):
    """Preserve individual attacks, including hits sharing one grid cell."""
    notes = []
    for track in mid.tracks:
        pending = defaultdict(deque)
        tick = 0
        for msg in track:
            tick += msg.time
            if msg.type not in ("note_on", "note_off") or msg.note != pitch:
                continue
            beat = tick / mid.ticks_per_beat
            if msg.type == "note_on" and msg.velocity:
                if beat < end_beat:
                    note = dict(start_time=beat, velocity=msg.velocity, duration=0.25)
                    notes.append(note)
                    pending[msg.channel].append(note)
            elif pending[msg.channel]:
                note = pending[msg.channel].popleft()
                note["duration"] = max(1 / mid.ticks_per_beat, beat - note["start_time"])
    return sorted(notes, key=lambda note: note["start_time"])


def midi_velocity_lanes(mid, bars, steps_per_bar, nearest):
    ticks_per_beat = mid.ticks_per_beat
    # Keep legacy seed timing for old checkpoints. New training and sampling
    # share nearest-sixteenth timing, including non-divisible MIDI resolutions.
    ticks_per_step = ticks_per_beat / 4 if nearest else ticks_per_beat // 4

    if ticks_per_step <= 0:
        raise ValueError(f"Bad ticks_per_step computed from ticks_per_beat={ticks_per_beat}")

    T = bars * steps_per_bar
    total_ticks = T * ticks_per_step

    velocities = {}

    for abs_ticks, pitch, velocity in _collect_note_ons(mid):
        if abs_ticks < 0 or abs_ticks >= total_ticks:
            continue

        step = round(abs_ticks / ticks_per_step) if nearest else int(abs_ticks // ticks_per_step)
        if step < 0 or step >= T:
            continue

        if pitch not in velocities:
            velocities[pitch] = [0] * T
        velocities[pitch][step] = max(velocities[pitch][step], velocity)

    return velocities


def midi_file_to_multi_pitch_grids(
    path: str,
    bars: int = 8,
    steps_per_bar: int = 16,
    *,
    nearest: bool = False,
) -> Dict[int, Tuple[torch.Tensor, torch.Tensor]]:
    """
    Convert a MIDI file into multiple samples, one per pitch.
    Each sample:
      hit: (T,) float32 in {0,1}
      vel: (T,) float32 in [0,1] with 0 where hit==0
    """
    import torch
    velocities = midi_velocity_lanes(mido.MidiFile(path), bars, steps_per_bar, nearest)
    grids = {}
    for pitch, values in velocities.items():
        vel = torch.tensor(values, dtype=torch.float32) / 127
        grids[pitch] = ((vel > 0).float(), vel)
    return grids


def pick_velocity_lane(midi_dir, bars, steps_per_bar, debug, nearest, previous=None):
    with seed_pool(os.path.join(THIS_DIR, 'MIDI'), midi_dir) as files:
        return _choose_lane(files, midi_dir, bars, steps_per_bar, debug, nearest, previous)


def _choose_lane(files, midi_dir, bars, steps_per_bar, debug, nearest, previous):
    log(debug, f'Found {len(files)} MIDI files (bundled + user seeds, or explicit override)')
    if not files:
        raise FileNotFoundError(f'No .mid/.midi files found for {midi_dir}')

    random.shuffle(files)

    fallback = None
    for path_ in files:
        try:
            with path_.open('rb') as stream:
                mid = mido.MidiFile(file=stream)
            lanes = midi_velocity_lanes(mid, bars, steps_per_bar, nearest)
        except (OSError, EOFError, ValueError, KeyError, BadZipFile) as exc:
            log(debug, f"Skipping unreadable MIDI {path_}: {exc}")
            continue
        # Count distinct steps so switching out of Raw also yields four hits.
        eligible = [pitch for pitch, lane in lanes.items() if sum(map(bool, lane)) >= MIN_HITS]
        choices = [pitch for pitch in eligible if lanes[pitch] != previous]
        if choices:
            pitch = random.choice(choices)
            return lanes[pitch], raw_lane(mid, pitch, bars * steps_per_bar / 4)
        if eligible and fallback is None:
            fallback = previous, raw_lane(mid, eligible[0], bars * steps_per_bar / 4)

    if fallback is not None:
        return fallback

    raise RuntimeError("No MIDI lane has at least four distinct hits in the selected range.")


# ---------------------------
# Main
# ---------------------------

def random_seed(args):
    from random_midi_input import generate_random_single_voice_sample, RandomMidiInputConfig
    return generate_random_single_voice_sample(
        max(MIN_HITS, args.n_hits), max(1, args.vel_lo), max(1, args.vel_hi),
        RandomMidiInputConfig(args.bars, args.steps_per_bar))


def main() -> None:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--source_only", action="store_true")
    mode.add_argument("--seed_velocities", type=json.loads)
    mode.add_argument("--self-test", action="store_true", help="Verify runtime/model without generating music")
    parser.add_argument("--previous_velocities", type=json.loads)
    parser.add_argument("--midi_dir", type=str, default="MIDI")
    parser.add_argument("--bars", type=int, default=8)
    parser.add_argument("--steps_per_bar", type=int, default=16)
    parser.add_argument("--edit_fraction", type=float, default=0.25)
    parser.add_argument("--n_iters", type=int, default=8)
    parser.add_argument("--temperature_hit", type=float, default=0.85)
    parser.add_argument("--sigma_floor", type=float, default=0.08)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--debug", type=int, default=0)
    parser.add_argument("--n_hits", type=int, default=24)
    parser.add_argument("--vel_lo", type=int, default=40)
    parser.add_argument("--vel_hi", type=int, default=110)
    parser.add_argument("--gen_from_midi", action="store_true")
    parser.add_argument("--keep_seed_input", action="store_true")
    args = parser.parse_args()
    if args.bars * args.steps_per_bar < MIN_HITS:
        parser.error("A rhythm needs at least four steps.")
    if args.source_only and args.gen_from_midi:
        velocities, raw = pick_velocity_lane(args.midi_dir, args.bars, args.steps_per_bar,
                                        args.debug, nearest=True, previous=args.previous_velocities)
        print(json.dumps({"hit": [int(v > 0) for v in velocities], "vel": velocities, "raw": raw}))
        return

    import torch
    if args.self_test:
        if mido is None:
            raise ImportError("MIDI parsing dependency could not be loaded.") from _mido_err
        model = load_first_model(device='cpu')
        steps = args.bars * args.steps_per_bar
        with torch.inference_mode():
            output = model(torch.zeros(1, model.in_proj.in_channels, steps))
        if any(value.shape != (1, steps) or not torch.isfinite(value).all() for value in output.values()):
            raise RuntimeError("The model failed its synthetic inference self-test.")
        print(json.dumps({'ok': True, 'device_root': DEVICE_ROOT, 'user_midi': str(user_midi_dir())}))
        return

    debug = bool(args.debug)

    log(debug, f"Python={sys.version.split()[0]} torch={torch.__version__}")
    log(debug, f"cwd={os.getcwd()}")


    if args.source_only:
        h, v = random_seed(args)
        print(json.dumps({"hit": h.int().tolist(), "vel": (v * 127).round().int().tolist()}))
        return

    from hit_generator import sample_variation
    model = load_first_model(device=args.device, debug=debug)
    if args.seed_velocities is not None:
        values = args.seed_velocities
        if len(values) != args.bars * args.steps_per_bar or any(
                type(v) is not int or not 0 <= v <= 127 for v in values):
            raise ValueError("Invalid seed velocities")
        ref_vel = torch.tensor(values, dtype=torch.float32) / 127
        ref_hit = (ref_vel > 0).float()
    else:
        # Preserve the standalone CLI's legacy seed cache.
        cache_path = resolve_seed_cache_path()
        cached = load_seed_input(cache_path) if args.keep_seed_input else None
        if cached is not None and int(cached[0].sum()) >= MIN_HITS:
            ref_hit, ref_vel, _ = cached
        else:
            if args.gen_from_midi:
                values, _ = pick_velocity_lane(args.midi_dir, args.bars, args.steps_per_bar,
                                            debug, model.variation_version == 2)
                ref_vel = torch.tensor(values, dtype=torch.float32) / 127
                ref_hit = (ref_vel > 0).float()
            else:
                ref_hit, ref_vel = random_seed(args)
            save_seed_input(cache_path, ref_hit, ref_vel, meta=vars(args))

    log(debug, f"Running sample_variation: edit_fraction={args.edit_fraction} n_iters={args.n_iters} temp={args.temperature_hit}")

    h, v = sample_variation(
        model,
        ref_hit=ref_hit,
        ref_vel=ref_vel,
        n_iters=args.n_iters,
        device=args.device,
        edit_fraction=args.edit_fraction,
        temperature_hit=args.temperature_hit,
        sigma_floor=args.sigma_floor,
    )

    hit = h.detach().cpu().numpy().astype(int).tolist()
    vel = (v.detach().cpu().numpy() * 127.0).round().astype(int).tolist()

    # Preserve the strongest original accents if sampling removed too many.
    missing = MIN_HITS - sum(hit)
    if missing > 0:
        source = (ref_vel * 127).round().int().tolist()
        removed = [i for i, velocity in enumerate(source) if velocity and not hit[i]]
        if len(removed) < missing:
            raise ValueError("Select a seed with at least four hits.")
        for i in sorted(removed, key=source.__getitem__, reverse=True)[:missing]:
            hit[i], vel[i] = 1, source[i]

    # Keep original output format (stdout JSON)
    print(json.dumps({"hit": hit, "vel": vel}))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        # Always print traceback to stderr so Node can show it
        traceback.print_exc(file=sys.stderr)
        raise
