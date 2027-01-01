import os
import sys
import json
import random
import argparse
import traceback
import torch
from typing import Dict, List, Tuple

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

from random_midi_input import generate_random_single_voice_sample, RandomMidiInputConfig
from hit_generator import SingleVoiceTCN
from user_data import user_data_dir, user_midi_dir, seed_files

# New API (added in your updated model code)
try:
    from hit_generator import sample_variation
except Exception as e:
    sample_variation = None
    _import_err = e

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
    torch.save({"hit": hit.cpu(), "vel": vel.cpu(), "meta": meta}, path)


def load_seed_input(path: str) -> tuple[torch.Tensor, torch.Tensor, dict] | None:
    if not os.path.exists(path):
        return None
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
    if mido is None:
        raise ImportError(
            "mido is required to parse MIDI files in inference.py. "
            "Install it (pip install mido) or run inference in the same env as training."
        ) from _mido_err

    mid = mido.MidiFile(path)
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

    grids = {}
    for pitch, values in velocities.items():
        vel = torch.tensor(values, dtype=torch.float32) / 127
        grids[pitch] = ((vel > 0).float(), vel)
    return grids


def pick_random_nonempty_sample_from_midi_folder(
    midi_dir: str,
    bars: int = 8,
    steps_per_bar: int = 16,
    debug: bool = False,
    nearest: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Pick a random .mid/.midi file from midi_dir, parse it into pitch-samples,
    pick a random non-empty pitch sample (>=1 hit), and return (hit, vel).
    """
    # Try both layouts:
    # - midi_dir passed as "MIDI" when cwd is patch dir
    # - midi_dir passed as "MIDI" when cwd is w1_hit_infer (still ok)
    # - OR user passes w1_hit_infer/MIDI
    files = [str(p) for p in seed_files(os.path.join(THIS_DIR, 'MIDI'), midi_dir)]
    log(debug, f'Found {len(files)} MIDI files (bundled + user seeds, or explicit override)')
    if not files:
        raise FileNotFoundError(f'No .mid/.midi files found for {midi_dir}')

    random.shuffle(files)

    for path_ in files:
        grids = midi_file_to_multi_pitch_grids(path_, bars=bars, steps_per_bar=steps_per_bar, nearest=nearest)
        nonempty = [(p, hv) for p, hv in grids.items() if int(hv[0].sum().item()) > 0]
        log(debug, f"{os.path.basename(path_)} pitches={len(grids)} nonempty={len(nonempty)}")

        if not nonempty:
            continue
        pitch, (hit, vel) = random.choice(nonempty)
        log(debug, f"Selected pitch={pitch} hits={int(hit.sum().item())}")
        return hit, vel

    raise RuntimeError("All MIDI files parsed to empty grids within the chosen bars/length.")


# ---------------------------
# Main
# ---------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true", help="Verify runtime/model without generating music")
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
    log(debug, f"argv={sys.argv}")

    if sample_variation is None:
        raise ImportError(
            "Could not import sample_variation from hit_generator. "
            "Make sure your updated hit_generator.py exports sample_variation."
        ) from _import_err

    model = load_first_model(device=args.device, debug=debug)

    cache_path = resolve_seed_cache_path()
    cached = None
    
    if args.keep_seed_input:
        cached = load_seed_input(cache_path)
        if cached is None:
            log(debug, "keep_seed_input=1 but no cache yet; generating one.")
        else:
            ref_hit, ref_vel, meta = cached
            log(debug, f"Using cached seed input from {cache_path} meta={meta}")
    
    if (not args.keep_seed_input) or (cached is None):
        # Generate/pick a new seed input
        if args.gen_from_midi:
            ref_hit, ref_vel = pick_random_nonempty_sample_from_midi_folder(
                midi_dir=args.midi_dir,
                bars=args.bars,
                steps_per_bar=args.steps_per_bar,
                debug=debug,
                nearest=model.variation_version == 2,
            )
            meta = {
                "source": "midi",
                "midi_dir": args.midi_dir,
                "bars": args.bars,
                "steps_per_bar": args.steps_per_bar,
            }
        else:
            ref_hit, ref_vel = generate_random_single_voice_sample(
                n_hits=args.n_hits,
                vel_lo=args.vel_lo,
                vel_hi=args.vel_hi,
                cfg=RandomMidiInputConfig(bars=args.bars, steps_per_bar=args.steps_per_bar),
            )
            meta = {
                "source": "params",
                "n_hits": args.n_hits,
                "vel_lo": args.vel_lo,
                "vel_hi": args.vel_hi,
                "bars": args.bars,
                "steps_per_bar": args.steps_per_bar,
            }
    
        # Always save "latest seed input" (so OFF updates it, ON can later lock it)
        save_seed_input(cache_path, ref_hit, ref_vel, meta=meta)
        log(debug, f"Saved seed input cache -> {cache_path} meta={meta}")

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

    # Keep original output format (stdout JSON)
    print(json.dumps({"hit": hit, "vel": vel}))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        # Always print traceback to stderr so Node can show it
        traceback.print_exc(file=sys.stderr)
        raise
