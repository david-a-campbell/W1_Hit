"""Measure the actual CPU sampler or audition its output with a local MIDI file."""
from __future__ import annotations

import argparse
from pathlib import Path
import tempfile

import numpy as np
import torch

from midi_export import MidiExportConfig, export_single_voice_steps_to_midi
from rhythm_data import midi_file_to_multi_pitch_grids
from hit_generator import sample_variation
from inference import load_model


def bar_difference(hit):
    return (hit[16:] - hit[:-16]).abs().mean()


@torch.no_grad()
def variation_metrics(model, lanes, *, seed=42, limit=64):
    """Run the Live defaults on a fixed subset of held-out lanes, without writing any MIDI."""
    indices = np.random.default_rng(seed).permutation(len(lanes))[:limit]
    model.cpu().eval()
    report = {}
    for fraction in (0.1, 0.3, 0.7):
        torch.manual_seed(seed)
        rows = []
        for lane in lanes[indices]:
            vel = torch.from_numpy(lane).float() / 127
            hit = (vel > 0).float()
            out, accent = sample_variation(model, hit, vel, edit_fraction=fraction)
            rows.append({
                "changed_steps": (out != hit).sum().item(),
                "retained_hits": ((out * hit).sum() / hit.sum()).item(),
                "retained_accent_weight": ((out * vel).sum() / vel.sum()).item(),
                "absolute_hit_count_change": (out.sum() - hit.sum()).abs().item(),
                "bar_difference_change": (bar_difference(out) - bar_difference(hit)).item(),
                "unchanged": torch.equal(hit, out),
                "silent": not bool((out * accent).any()),
            })
        report[str(fraction)] = {key: float(np.mean([r[key] for r in rows])) for key in rows[0]}
    return {"seeds": len(indices), "variation": report}


def audition(run, midi, pitch=None, seed=42):
    """Create matched eight-bar clips without touching Live or the user's seed cache."""
    run = Path(run).expanduser()
    model = load_model(run / "best.pt")
    lanes = midi_file_to_multi_pitch_grids(str(Path(midi).expanduser()), nearest=True)
    if not lanes or (pitch is not None and pitch not in lanes):
        raise ValueError(f"Choose a pitch with notes in the first eight bars. Found {sorted(lanes)}")
    if pitch is None:
        pitch = max(lanes, key=lambda p: lanes[p][0].sum().item())
    hit, vel = lanes[pitch]
    folder = Path(tempfile.mkdtemp(dir=run, prefix=f"audition-pitch-{pitch}-"))
    cfg = MidiExportConfig(voice_pitch=pitch)
    for amount in (0, 10, 30, 70):
        torch.manual_seed(seed)
        h, v = sample_variation(model, hit, vel, edit_fraction=amount / 100)
        name = f"{amount:02d}-variation" if amount else "00-seed"
        export_single_voice_steps_to_midi(h, v, str(folder), cfg, name)
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", help="Training run folder")
    parser.add_argument("midi", help="Your source MIDI file")
    parser.add_argument("--pitch", type=int, help="MIDI pitch, defaults to busiest lane")
    parser.add_argument("--seed", type=int, default=42)
    print(audition(**vars(parser.parse_args())))
