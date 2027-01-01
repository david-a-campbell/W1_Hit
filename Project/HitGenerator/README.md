# Train W1 Hit

The goal is to change a few notes while keeping the original groove recognizable. The trainer looks for bars within one pitch lane that sound related but differ by a few hits. W1 Hit learns which notes change between those bars, where a missing beat belongs, and how loud a new note should be.

## Start on your Mac

Open [hit_generator.ipynb](hit_generator.ipynb) in your Python environment and run the cells in order. The defaults use the bundled MIDI folder and the Mac GPU. Check for `mps` in the first cell. You can also run the same training from Terminal.

From the repository root with a native Apple Silicon Python 3.11, the following creates a separate environment using the versions tested with the device.

```sh
cd Project/HitGenerator
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install "numpy<2" "mido>=1.3,<2" "torch==2.2.2"
python train.py
```

Run subsequent commands from this folder with that environment active. For a notebook kernel, install `ipykernel` in the same environment and select that Python in your notebook editor.

- **Your own training folder** — Run `python train.py --midi-dir "/path/to/MIDI"`. Repeat `--midi-dir` to combine folders. An explicit list replaces the default. The trainer reads subfolders and leaves the files untouched. The device's personal seed folder is only used for training if you include it.
- **Sparse rhythms** — One hit qualifies by default. Use `--min-hits 4` to restore the previous minimum. Each pitch is counted separately after merging simultaneous notes.
- **Memory and speed** — The default batch size is 128. Try `--batch-size 64` if other programs need the memory. Automatic device selection prefers MPS, then CUDA, then CPU. Use `--device cpu` to force CPU training.
- **Pause and continue** — Interrupt the training cell or press Control-C in Terminal after an epoch finishes. Run `python train.py --resume runs/YOUR-RUN --epochs 100` to continue to 100 total epochs. Resume restores the saved settings, model, optimizer, learning rate schedule and epoch. Start a fresh run if the training data changes.

## Compare the results

Every run has a new folder inside `runs/`. No training command replaces the shipped device, installed model, seed library or Lock Seed cache.

| File | Use |
| --- | --- |
| `best.pt` | Model selected on validation rhythms. Use this one for listening. |
| `last.pt` | Recovery checkpoint for continuing the run. |
| `config.json` | Training settings, source folders and fingerprints of the three data splits. |
| `metrics.json` | Epoch history, final test scores and results from the CPU sampler. |

Use the last notebook cell or run the following with one of your own MIDI files.

```sh
python audition.py runs/YOUR-RUN "/path/to/beat.mid" --pitch 36
```

The command creates a new folder with four eight-bar clips. Drag them onto the same instrument and listen at the same tempo. The first is the quantized seed. The others use Variation 0.10, 0.30 and 0.70. Leave out `--pitch` to use the busiest pitch. Add `--seed 123` for another take.

Listen for the original accents, space between hits, a recognizable pulse, and a change that fits the rest of the phrase. Try a sparse pattern, a steady pulse, a syncopated groove and a busy pattern. Scores alone cannot tell you which take feels best.

**Using the result in Live** requires the updated sampler in this checkout for the new behavior. For a source build, back up the existing model outside `w1_hit_infer/Loader/models/` and put only the chosen `best.pt` in that folder. For the packaged device, build the installer with the updated runtime and chosen model. The existing installer has its original sampler built in. Training never publishes a release.

## What the trainer measures

- Every file is read once per run using the same nearest-sixteenth reader as the new sampler. The first eight bars of 4/4 provide 128 positions per pitch. All channels count. Coincident hits keep the highest velocity. The grid captures accents and placement, without sub-sixteenth timing.
- Whole files and rhythmically identical copies stay together. The split is approximately 80/10/10 by file group. Evaluation excludes any lane already seen, ignoring pitch, velocity and whole-bar rotations. You need enough distinct MIDI files for three nonempty sets and some related bars in training.
- In a rewrite example, the input and target use different bars from the same performance. The bars share at least half their combined hit positions and differ in one to four places. The other task fills scattered gaps, beats, bars and phrase endings. Augmentation rotates whole two-bar phrases and scales a performance's dynamics together.
- The shared three-channel network reads hits, velocities and an edit instruction. Zero locks the step, +1 hides it for infilling, and −1 supplies a bar to vary. Training penalizes onset errors, changes in bar density and beat subdivisions, accent errors and poorly estimated velocity spread. Common patterns are downweighted.
- **Edit AP** measures how well the model ranks the actual changes in paired bars. **Mask F1** measures missing-hit reconstruction. **Velocity MAE** reports average accent error in MIDI units. Validation uses fixed examples. Selection combines infill loss (40%) with rewrite loss and the edit ranking penalty (60%). The learning rate drops on plateaus. Training stops at 100 epochs by default or after 15 epochs without a new best score.
- After selection, the trainer tests unseen rhythms and runs up to 64 of them through the CPU sampler at three Variation settings. `retained_hits` is the mean fraction of original hit positions kept. `changed_steps` counts additions and removals, so a moved hit counts twice. `bar_difference_change` measures the change in disagreement between adjacent bars.
- New checkpoints use a limited number of edits based on the seed density and Variation. Zero Variation returns the seed. Positive Variation requests at least one change on a nonempty lane. The loudest original hit stays locked, unchanged hits retain their velocities, and each committed edit becomes context for later passes. Older checkpoints keep their existing sampler and timing.
