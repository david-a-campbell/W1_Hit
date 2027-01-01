"""Loss and fixed held-out probes for groove editing and infilling."""
from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F


def masked_average(values, weights):
    return (values * weights).sum(-1) / weights.sum(-1).clamp_min(1)


def loss_per_lane(out, batch):
    """Score only editable steps. Each lane counts once regardless of density."""
    mask, hit, vel = batch[:, 2].abs(), batch[:, 3], batch[:, 4]
    logits = out["hit_logits"]
    bce = F.binary_cross_entropy_with_logits(logits, hit, reduction="none")
    onset = masked_average(bce, mask)

    # Penalize changing how busy each bar feels and displacing its pulse.
    # Errors cancel within a bar or beat subdivision, allowing local moves.
    error = mask * (logits.sigmoid() - hit)
    bar_error = error.reshape(-1, 8, 16).sum(2).square().sum(1)
    pulse_error = error.reshape(-1, 32, 4).sum(1).square().sum(1)
    groove = (bar_error + pulse_error) / mask.sum(1).clamp_min(1)

    # Huber estimates accents. Fit the sampler's log standard deviation to
    # the residual separately so a wide spread can't hide a poor mean.
    mu = out["vel_mu"]
    raw = out["vel_log_sigma"]
    log_sd = raw.clamp(-3.9, -1.5)
    residual = (mu.detach() - vel) * (-log_sd).exp()
    nll = log_sd + 0.5 * residual.square() + (raw - log_sd).square()
    dynamics = F.smooth_l1_loss(mu, vel, reduction="none", beta=0.1)
    accent = masked_average(dynamics + 0.025 * nll, mask * hit)
    return onset + 0.06 * groove + accent


def make_probes(data, seed):
    """Identical, unaugmented questions at every epoch, separate from train RNG."""
    probes = {}
    for task, idx in (("mask", np.arange(len(data))), ("rewrite", np.flatnonzero(data.paired))):
        if len(idx):
            rng = np.random.default_rng(seed)
            probes[task] = torch.cat([data.batch(idx, rng, task=task, augment=False) for _ in range(2)])
    return probes


def edit_average_precision(logits, batch):
    """Rank flips, not just predicted hits. Copying the input earns no special credit."""
    seed, mode, target = batch[:, 0], batch[:, 2], batch[:, 3]
    scores = (logits * (1 - 2 * seed)).masked_fill(mode != -1, -torch.inf)
    changed = (target != seed).float().gather(1, scores.argsort(1, descending=True))
    precision = changed.cumsum(1) / torch.arange(1, changed.shape[1] + 1)
    return masked_average(precision, changed)


@torch.no_grad()
def evaluate(model, probes, batch_size, device):
    """Accumulate on CPU once per task, not once per GPU step."""
    model.eval()
    report = {}
    for task, data in probes.items():
        losses, logits, mus = [], [], []
        for batch in data.split(batch_size):
            batch = batch.to(device)
            out = model(batch[:, :3])
            losses.append(loss_per_lane(out, batch))
            logits.append(out["hit_logits"])
            mus.append(out["vel_mu"])
        logits, mu = torch.cat(logits).cpu(), torch.cat(mus).cpu()
        mask, hit = data[:, 2].abs(), data[:, 3]
        pred = (logits >= 0).float()
        mae = ((mu - data[:, 4]).abs() * hit * mask).sum() / (hit * mask).sum().clamp_min(1)
        report[task] = {
            "loss": torch.cat(losses).mean().item(),
            "hit_f1": (2 * (pred * hit * mask).sum() / ((pred + hit) * mask).sum().clamp_min(1)).item(),
            "velocity_mae_midi": (127 * mae).item(),
        }
        if task == "rewrite":
            report[task]["edit_ap"] = edit_average_precision(logits, data).mean().item()
    # Reward proposing the changes found in real variations. Reconstruction
    # alone can give a high hit F1 simply by copying every supplied note.
    score = report["mask"]["loss"]
    if "rewrite" in report:
        rewrite = report["rewrite"]
        score = 0.4 * score + 0.6 * (rewrite["loss"] + 0.25 * (1 - rewrite["edit_ap"]))
    report["selection_loss"] = score
    return report
