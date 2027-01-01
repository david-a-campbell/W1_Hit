"""Train a W1 Hit variation model on a Mac or CPU. See README.md."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager

import numpy as np
import torch

from objective import evaluate, loss_per_lane, make_probes
from rhythm_data import HERE, RUNTIME, read_corpus, split_corpus
from audition import variation_metrics
from hit_generator import SingleVoiceTCN
from inference import load_model


MODEL = dict(in_channels=3, hidden=96, kernel_size=3, dilations=(1, 2, 4, 8, 16, 32, 1, 2),
             dropout=0.12, predict_sigma=True)


def select_device(requested):
    if requested == "auto":
        if torch.backends.mps.is_available():
            return "mps"
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable. Use a native Apple Silicon Python or --device cpu.")
    return requested


@contextmanager
def stay_awake():
    # Prevent idle sleep only while training. Allow the display to sleep.
    proc = None
    if sys.platform == "darwin" and shutil.which("caffeinate"):
        proc = subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
    try:
        yield
    finally:
        if proc is not None:
            proc.terminate()
            proc.wait()


def save_atomic(value, path):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        torch.save(value, tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def new_model(config):
    model = SingleVoiceTCN(**config)
    for head in (model.hit_head, model.vel_head, model.sigma_head):
        torch.nn.init.normal_(head.weight, std=0.01)
        torch.nn.init.zeros_(head.bias)
    torch.nn.init.constant_(model.sigma_head.bias, math.log(0.13))
    model.variation_version = 2
    return model


def train_epoch(model, data, optimizer, batch_size, device, seed):
    # Epoch-local random streams mean resuming doesn't replay the first epoch.
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    order = data.epoch_indices(rng)
    model.train()
    total = torch.zeros((), device=device)
    for first in range(0, len(order), batch_size):
        idx = order[first:first + batch_size]
        batch = data.batch(idx, rng).to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = loss_per_lane(model(batch[:, :3]), batch).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=False)
        optimizer.step()
        total += loss.detach() * len(idx)
    return total.item() / len(order)


def fit(splits, run, config, device, epochs, state=None):
    seed, batch_size = config["seed"], config["batch_size"]
    torch.manual_seed(seed)
    model = new_model(config["model"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=0.01, foreach=False)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.5, patience=4, threshold=0.0002, threshold_mode="abs", min_lr=2e-5)
    validation = make_probes(splits["validation"], seed + 10000)
    best, best_epoch, start = math.inf, 0, 1
    history = []
    if state is not None:
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start = state["epoch"] + 1
        best, best_epoch = state["best_loss"], state["best_epoch"]
        history = state["history"]
    for epoch in range(start, epochs + 1):
        t0 = time.monotonic()
        if epoch <= 3:
            optimizer.param_groups[0]["lr"] = config["lr"] * epoch / 3
        lr = optimizer.param_groups[0]["lr"]
        loss = train_epoch(model, splits["train"], optimizer, batch_size, device, seed + epoch)
        metrics = evaluate(model, validation, batch_size, device)
        score = metrics["selection_loss"]
        if not math.isfinite(loss) or not math.isfinite(score):
            raise FloatingPointError("Non-finite loss. The previous epoch's checkpoint is intact.")
        scheduler.step(score)
        history.append(dict(epoch=epoch, train_loss=loss, lr=lr, validation=metrics))
        improved = score < best
        if improved:
            best, best_epoch = score, epoch
        weights = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        if improved:
            save_atomic(dict(model_config=config["model"], model_state_dict=weights,
                             variation_version=2, epoch=epoch, best_loss=best,
                             validation=metrics), run / "best.pt")
        save_atomic(dict(config=config, epoch=epoch, best_loss=best, best_epoch=best_epoch,
                         model_state_dict=weights, optimizer=optimizer.state_dict(),
                         scheduler=scheduler.state_dict(), history=history), run / "last.pt")
        edit_ap = metrics.get("rewrite", {}).get("edit_ap")
        ap_text = f"{edit_ap:.3f}" if edit_ap is not None else "n/a"
        print(f"{epoch:3d}  train {loss:.4f}  val {score:.4f}  edit AP {ap_text}  "
              f"mask F1 {metrics['mask']['hit_f1']:.3f}  lr {lr:.2g}  "
              f"{time.monotonic()-t0:.1f}s{'  best' if improved else ''}", flush=True)
        if epoch - best_epoch >= config["patience"]:
            print(f"Early stop after {config['patience']} epochs without improvement.")
            break
    return best_epoch, history


def train(*, midi_dirs=None, resume=None, epochs=100, batch_size=128, lr=0.0015,
          min_hits=1, seed=42, patience=15, device="auto", output=None):
    device = select_device(device)
    state = None
    if resume is not None:
        run = Path(resume).expanduser().resolve()
        state = torch.load(run / "last.pt", map_location="cpu", weights_only=True)
        config = state["config"]
        if not (run / "best.pt").is_file():
            raise FileNotFoundError(f"Missing best.pt in {run}")
        if midi_dirs is not None or output is not None:
            raise ValueError("Resume uses the original MIDI folders and run directory.")
    else:
        if not (1 <= min_hits <= 128 and batch_size > 0 and patience > 0 and math.isfinite(lr) and lr > 0):
            raise ValueError("Use 1–128 minimum hits and positive batch size, patience and learning rate.")
        roots = midi_dirs or [RUNTIME / "MIDI"]
        config = dict(model=MODEL, seed=seed, min_hits=min_hits, batch_size=batch_size, lr=lr,
                      patience=patience, midi_dirs=[str(Path(root).expanduser().resolve()) for root in roots])
    if epochs < 1:
        raise ValueError("epochs must be positive")
    print(f"Training on {device} with PyTorch {torch.__version__}", flush=True)
    splits = split_corpus(read_corpus(config["midi_dirs"], config["min_hits"]), config["seed"])
    if not splits["train"].paired.any():
        raise ValueError("No related bars to teach variation. Add MIDI with small changes across bars.")
    signature = {k: data.fingerprint for k, data in splits.items()}
    if state is not None:
        if config["fingerprint"] != signature:
            raise ValueError("MIDI split changed since this run. Start a new run to keep evaluation separate.")
        # A paused continuation must not show the old run's test report as current.
        if epochs > state["epoch"] and (run / "metrics.json").exists():
            (run / "metrics.json").replace(run / f"metrics-through-{state['epoch']}.json")
    else:
        config["fingerprint"] = signature
        if output is None:
            runs = HERE / "runs"
            runs.mkdir(exist_ok=True)
            run = Path(tempfile.mkdtemp(prefix=time.strftime("%Y%m%d-%H%M%S-"), dir=runs))
        else:
            run = Path(output).expanduser().resolve()
            run.mkdir(parents=True, exist_ok=False)
        (run / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"Run folder: {run}", flush=True)
    for key, data in splits.items():
        print(f"{key}: {len(data):,} lanes, {data.paired.sum():,} with related bars")
    with stay_awake():
        try:
            best_epoch, history = fit(splits, run, config, device, epochs, state)
        except KeyboardInterrupt:
            print(f"Stopped. Resume from the last complete epoch with --resume '{run}'"
                  if (run / "last.pt").exists() else "Stopped before the first epoch finished.")
            return run
        # Test only after model selection. Load through exactly the same path as Live.
        model = load_model(run / "best.pt", device)
        test = evaluate(model, make_probes(splits["test"], config["seed"] + 20000),
                        config["batch_size"], device)
        sampler = variation_metrics(model, splits["test"].lanes, seed=config["seed"])
        report = dict(best_epoch=best_epoch, epochs=len(history), test=test, sampler=sampler, history=history)
        (run / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(f"Best epoch {best_epoch}. Test: {json.dumps(test)}")
        print(f"At Variation 0.30: {json.dumps(sampler['variation']['0.3'])}")
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--midi-dir", action="append", dest="midi_dirs",
                        help="Training folder, optionally repeated. Defaults to factory MIDI only.")
    parser.add_argument("--epochs", type=int, default=100, help="Maximum total epochs, including resumed epochs")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.0015)
    parser.add_argument("--min-hits", type=int, default=1)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "mps", "cpu", "cuda"), default="auto")
    parser.add_argument("--output", help="New run directory, defaults to runs/<timestamp>-<id>")
    parser.add_argument("--resume", help="Run directory containing last.pt and best.pt. Restores saved settings.")
    train(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
