# 🎛 W1 Hit
### An AI-powered MIDI rhythm generator with Ableton Live integration

**Music is defined as a sound that repeats.**  
**Rhythm shares the same definition and thus is the basis of all music.**

## 🎥 Watch W1 Hit in Action

[![Watch Demo](Project/assets/images/youtube.png)](https://www.youtube.com/watch?v=_T7xdkHrhdY&list=PLsiOsr6GTMwA_rPbjW5LoMZNaP5CVeZ2F)

🇯🇲 Example songs created with W1 Hit:  
[Riddim 1](https://drive.google.com/file/d/1S0ALTq5Npl47KQ3VaoLrNTd0RcNZU6xY/view?usp=sharing)
[Riddim 2](https://drive.google.com/file/d/1A7YmxghzXO1f03oh6YUJPuZ4DZBoisaK/view?usp=sharing)
[Riddim 3](https://drive.google.com/file/d/1oqbPUerFjXpN8j4oxPI2FK8zR71hyeVt/view?usp=sharing)
[Riddim 4](https://drive.google.com/file/d/1FmriT6fvw6RxeZCmze80KoW9syu1PVDR/view?usp=sharing)
[Riddim 5](https://drive.google.com/file/d/1nlN0NuU6IPopbJdtyPBtL-_8HsqvXh_g/view?usp=sharing)
[Riddim 6](https://drive.google.com/file/d/1pScFUl_QNvKAiv-LaRbAAddNdTEqn_rS/view?usp=sharing)

W1 Hit generates eight-bar, single-voice drum rhythms directly in an Ableton Live MIDI clip. A trained model and MIDI seeds are included. Generation runs locally on your CPU, without an API key or subscription.

## Install W1 Hit

**You need:** Ableton Live 11 or newer with Max for Live, which is included in Suite or available as an add-on for Standard. Mac requires macOS 15 or newer; Windows requires a 64-bit Intel/AMD PC.

### 1. Download for your computer

| Computer | W1 Hit 2.0.0 installer |
| --- | --- |
| Mac with Apple Silicon (M-series) | [Download for Apple Silicon](https://github.com/david-a-campbell/W1_Hit/releases/download/v2.0.0/W1_Hit-2.0.0-macOS-arm64.dmg) |
| Mac with Intel processor | [Download for Intel Mac](https://github.com/david-a-campbell/W1_Hit/releases/download/v2.0.0/W1_Hit-2.0.0-macOS-x86_64.dmg) |
| Windows, Intel/AMD 64-bit | [Download for Windows](https://github.com/david-a-campbell/W1_Hit/releases/download/v2.0.0/W1_Hit-2.0.0-Windows-x64.exe) |

Already have these files on your computer? Open **Installers.html** in the main folder in your browser for a simple download page.

### 2. Install

1. **Close Ableton Live.**
2. On Mac, open the downloaded DMG and launch **W1 Hit Installer**. On Windows, open the downloaded EXE.
3. Confirm the detected **Ableton User Library**. If you use a custom location, choose it with **Browse…**. Click **Install / Update**.
4. When installation completes, click **OK** to close the installer. On Mac, you can then eject the installer disk image.

Everything needed to run W1 Hit is included.

### 3. Open in Ableton

In Live, open **User Library → Presets → MIDI Effects → Max MIDI Effect → W1_Hit**. Drag **W1 HIT v2.amxd** onto a MIDI track **before** a Drum Rack or instrument. If you installed version 1, use **w1_hit.amxd**.

**Updating?** Use the new installer with the same User Library. Your personal MIDI is preserved automatically; you do not need to delete the old installation first. See [Your MIDI files](#your-midi-files) for where to add your own seeds.

## Make your first pattern

1. Create an **eight-bar MIDI clip in 4/4** on the device's track and open it in Clip View. Duplicate an existing clip before experimenting.
2. Enable **Voice Select**, then send the desired drum note into the device from a MIDI keyboard or Live's computer MIDI keyboard. Enable the track's MIDI input/monitoring as needed. Voice Select turns off after the note; without a selection, the target is MIDI note **36**.
3. Click **Next Rhythm** to write a source rhythm directly to the clip. This resets all three knobs to zero.
4. Raise **Variation** to enable **Temperature** and **Iterations**. Adjusting any enabled knob updates the clip from the same original rhythm. Return Variation to zero to restore it.

The seed comes from a random pitch lane in the bundled or personal MIDI files, **not from the clip you selected in Live**. The selected Live clip receives the result. No MIDI import or model setup is needed for the bundled device.

**Generation replaces the target pitch lane**, including its existing notes between beats 0 and 9999. Other pitches remain unchanged. The result starts at beat zero and spans 128 sixteenth-note steps (eight bars of 4/4); the device does not extend the clip loop for you. Each rhythm has at least four hits. If a variation removes too many, W1 Hit restores the strongest missing hits from the seed.

## Controls

| Control | What it does |
| --- | --- |
| Variation | Sets how much of the seed can change. |
| Temperature | Controls sampling randomness. |
| Iterations | Sets the number of refinement passes. Zero uses one pass when Variation is active. |
| Voice Select | Turn on, then play a note to choose a MIDI lane. |
| Raw | Plays the current source lane with its original timing, note lengths and velocities. All three knobs reset and stay disabled until you switch Raw off to restore the cleaned seed. |
| Next Rhythm | Picks a fresh source without model inference and resets the knobs. |

![W1 HIT v2 controls including Next Rhythm, Voice Select, Raw and the three variation knobs](Project/assets/images/w1_hit_annotated.png)

## Your MIDI files

Factory seeds remain in `W1_Hit/w1_hit_infer/MIDI/` and may be replaced by an update. Put your own `.mid` or `.midi` files in the separate personal folder:

- **macOS:** `~/Library/Application Support/W1 Hit/MIDI/`
- **Windows:** `%LOCALAPPDATA%\W1 Hit\MIDI\`

Normal generation reads both factory and personal MIDI seeds, including subfolders. The selected Live clip is still the output destination, not a seed. Each running device remembers up to 96 recent results by clip and pitch. Undo and Redo can recover the original seed, including its Raw timing, when the notes match a remembered result. If the notes have been edited by hand or the match is ambiguous, the device stops applying variations until it recognizes a result or you click Next Rhythm. This history ends when the device reloads. Advanced users can override the personal-data root with `W1_HIT_USER_DATA`.

Before updating an older installation, the installer compares its factory MIDI manifest with the old MIDI folder. Unknown or modified files are copied to the personal folder. Colliding filenames are preserved with a hash suffix. A full backup of the previous device is retained in a hidden `.W1_Hit-backup-…` sibling folder in the User Library. Keep it until you verify the update; it can occupy substantial disk space because it includes the old runtime. Existing personal MIDI is never replaced or removed by this installer.

**Manual replacement of the device folder cannot preserve files already deleted before running the installer. Back up your old MIDI folder before manually replacing it.**

## Troubleshooting

| Problem | What to check |
| --- | --- |
| Missing Python or dependency error | Close Live and rerun the current installer, selecting the same User Library. The normal installer includes its own runtime; no separate Python setup is needed. |
| W1 Hit is missing from Live’s browser | Confirm the installer used the same User Library configured in Live. Look under Presets → MIDI Effects → Max MIDI Effect → W1_Hit. |
| No notes appear | Select an editable MIDI clip in Clip View and check the target pitch. Choose a source with at least four distinct hits. |
| Notes appear but there is no sound | Check the instrument/Drum Rack, the selected drum pitch, and the clip's loop length. Play the clip to hear the generated notes. |
| Voice Select does not respond | Check that the track receives MIDI and that notes reach W1 Hit. |
| Moving to another computer | Run the installer for that computer’s processor and OS. Copy your personal MIDI folder separately. |

For detailed errors, open the device's Max editor and the **Max Console**.

All three installers pass automated clean-install, upgrade, personal-MIDI preservation, and installed-runtime model-loading checks. Mac builds also verify the installed Python framework signatures. The macOS generation workflow was tested in Live 12.4.6, and the device also loaded in Live 11.3.43. Running the device inside Live on Windows has not yet been verified.

<details>
<summary>Training and development</summary>

W1 Hit uses a Temporal Convolutional Network (TCN) on eight-bar, sixteenth-note MIDI grids. Each pitch lane provides a single-voice sample with hit and velocity data.

- `Max MIDI Effect/W1_Hit/` contains the complete device runtime, installers, model, and MIDI seeds.
- [Train and audition W1 Hit](Project/HitGenerator/README.md) with the [notebook](Project/HitGenerator/hit_generator.ipynb) or `python HitGenerator/train.py`. Each run saves its own model and recovery checkpoint, separate from the installed device.
- `Max MIDI Effect/W1_Hit/w1_hit_infer/Loader/models/` holds the inference model. The loader picks the first `.pt` filename in sorted order. New variation checkpoints use the updated sampler in this checkout. Rebuild the packaged runtime to include that behavior in an installer.
- `Max MIDI Effect/W1_Hit/w1_hit_infer/MIDI/` holds the source rhythms for training. Installers bundle them in `MIDI.zip`. W1 Hit reads rhythms directly from the archive and keeps your own MIDI files separate.
- `scripts/package_release.py` builds the complete release ZIP: `python3 scripts/package_release.py`.

The release package includes the device, runtime source, model, MIDI seeds, installers, README, and license. It excludes local virtual environments, seed caches, notebook checkpoints, and OS metadata. On maxforlive.com, use an **external/reference download** listing linking to the release page so users can select their platform; the `.amxd` alone omits required files. See the site's [distribution rules](https://maxforlive.com/library/zip.php).

**Manual installation from source (developers)**

Download and extract the source device ZIP from the [latest release](https://github.com/david-a-campbell/W1_Hit/releases/latest). Keep the entire `W1_Hit` folder together; the `.amxd` alone is insufficient.

Move `W1_Hit` into **User Library → Presets → MIDI Effects → Max MIDI Effect**. Then run `install/install_mac.command` on Mac or `install/install_win.bat` on Windows. These source installers download dependencies into a device-local `.venv` and need internet access. They use Python 3.10–3.12, preferring 3.11, and skip Conda. If no compatible Python is available, the Mac script uses uv to install Python 3.11 under your user account. The Windows script can install Python through winget. Opening the device does not install dependencies automatically.

Use the normal installer above for upgrades that need to migrate personal MIDI from an older device folder. Back up personal files before manually replacing any folder.


Contributions, issues, and suggestions are welcome.

</details>

Created by W1NGY. Free and open source under the [MIT license](https://github.com/david-a-campbell/W1_Hit/blob/main/Project/LICENSE).

<details>
<summary>Developer builds and signing</summary>

Source code, documentation, and local build outputs are inside `Project/`. Run developer commands from that folder. `Installers.html` stays at the repository root.

`.github/workflows/installers.yml` builds offline installers on three native GitHub runners: macOS Apple Silicon, macOS Intel, and Windows x64. Each build checks the packaged inference runtime without generating music, then tests a temporary install and upgrade, including personal-MIDI preservation, and loads the model from the installed copy. Mac builds also check the installed framework signatures. It never installs into the runner's actual User Library.

- **Test builds:** Actions → Build W1 Hit installers → Run workflow → enter a version. Download the artifacts from that workflow run.
- **Release builds:** publishing a versioned GitHub release triggers the builds and attaches the installers and SHA-256 files to that release.
- **Download pages:** after a successful installer workflow, `.github/workflows/installer-links.yml` checks the latest published release and commits updated links to `Project/README.md` and the root-level `Installers.html`. It only updates links when all three installers are available. It can also be run manually from Actions.
- **Local build:** install Python 3.11, `numpy<2`, `mido`, `torch==2.2.2`, and `pyinstaller>=6.11,<7`, then run `python packaging/build_installers.py --version 2.0.0` on the target OS. Windows builders should use PyTorch's CPU wheel index to avoid bundling CUDA dependencies.

The standalone runtime is selected automatically by the Node bridge. Source installs retain `.venv` support. The installers run as the logged-in user, request no Accessibility permission, and do not modify Homebrew or system Python. Windows EXEs are currently unsigned; configure a Windows signing provider separately before presenting them as signed builds.

For signed/notarized Mac artifacts, configure these GitHub Actions secrets:

| Secret | Value |
| --- | --- |
| `MACOS_CERTIFICATE_P12` | Base64-encoded **Developer ID Application** certificate and private key exported as a password-protected P12 |
| `MACOS_CERTIFICATE_PASSWORD` | Password for that P12 |
| `APPLE_ID` | Apple Developer account email used for notarization |
| `APPLE_APP_PASSWORD` | App-specific password for that account |
| `APPLE_TEAM_ID` | Apple Developer team ID |

Developer ID Application is for downloads outside the App Store; Apple Development and Apple Distribution certificates do not replace it. Builds without credentials produce unsigned artifacts. Builds with credentials import them into a temporary runner keychain, sign the embedded code and DMG, submit the DMG for notarization, and staple the ticket. Secrets and certificates must never be committed to Git. Test downloaded, quarantined builds on separate Macs and a Windows PC before announcing a release.

</details>
