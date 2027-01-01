# 🎛 W1 Hit
### An AI-powered MIDI rhythm generator with Ableton Live integration

**Music is defined as a sound that repeats.**  
**Rhythm shares the same definition and thus is the basis of all music.**

## 🎥 Watch W1 Hit in Action

[![Watch Demo](assets/images/youtube.png)](https://www.youtube.com/watch?v=ORlLNOC8kSM)

🇯🇲 Example songs created with W1 Hit:  
[Riddim 1](https://drive.google.com/file/d/1S0ALTq5Npl47KQ3VaoLrNTd0RcNZU6xY/view?usp=sharing)
[Riddim 2](https://drive.google.com/file/d/1A7YmxghzXO1f03oh6YUJPuZ4DZBoisaK/view?usp=sharing)
[Riddim 3](https://drive.google.com/file/d/1oqbPUerFjXpN8j4oxPI2FK8zR71hyeVt/view?usp=sharing)
[Riddim 4](https://drive.google.com/file/d/1FmriT6fvw6RxeZCmze80KoW9syu1PVDR/view?usp=sharing)
[Riddim 5](https://drive.google.com/file/d/1nlN0NuU6IPopbJdtyPBtL-_8HsqvXh_g/view?usp=sharing)
[Riddim 6](https://drive.google.com/file/d/1pScFUl_QNvKAiv-LaRbAAddNdTEqn_rS/view?usp=sharing)

W1 Hit generates eight-bar, single-voice drum rhythms directly in an Ableton Live MIDI clip. A trained model and MIDI seeds are included. Generation runs locally on your CPU, without an API key or subscription.

[Download W1 Hit 1.0.0](https://github.com/david-a-campbell/W1_Hit/releases/download/v1.0.0/W1_Hit-1.0.0.zip)

## Setup

**You need:** Ableton Live with Max for Live and Node for Max. Close Live before installing or updating.

1. Download the installer for your computer from [GitHub Releases](https://github.com/david-a-campbell/W1_Hit/releases), when available: **macOS arm64** for Apple Silicon, **macOS x86_64** for Intel, or **Windows x64** for Intel/AMD PCs.
2. On Mac, open the DMG and launch **W1 Hit Installer**. On Windows, open the installer EXE.
3. Check the detected **Ableton User Library** location (use Browse for a custom location), then click **Install / Update**. Python, PyTorch, the model, and bundled seeds are included; no separate dependency installer is required.
4. Open Live and load **User Library → Presets → MIDI Effects → Max MIDI Effect → W1_Hit → w1_hit.amxd** before a Drum Rack or instrument.

The automated Mac builds currently target macOS 15 or later. Windows builds target x64 Windows; Windows ARM is not included. Signing/notarization depends on the repository's Apple credentials being configured. Unsigned builds are test artifacts, not signed public releases.

<details>
<summary>Installing the source ZIP or older 1.0.0 release</summary>

**You need:** Ableton Live 11 or later with Max for Live, and Max 8.5.8 or later with Node for Max. Use Live Suite or Live Standard with the Max for Live add-on. Internet access is needed during installation to download Python packages.

1. **Download and extract** [W1_Hit-1.0.0.zip](https://github.com/david-a-campbell/W1_Hit/releases/download/v1.0.0/W1_Hit-1.0.0.zip). Use the complete release ZIP, rather than the `.amxd` file alone.
2. **Move the extracted `W1_Hit` folder** into your Ableton **User Library → Presets → MIDI Effects → Max MIDI Effect** folder. Keep all its contents together, and move it before running the installer.
3. **Install once.** Open the `install` folder inside `W1_Hit` and run the installer for your system:

   | macOS | Windows |
   | --- | --- |
   | `install_mac.command` | `install_win.bat` |

   Wait for **Done. You can now run the device.** The installer creates a local `.venv` containing the Python dependencies. It uses Python 3.10–3.12, preferring 3.11. If none is found, it attempts to install Python 3.11 using Homebrew on macOS or winget on Windows; on macOS it also attempts to install Homebrew if needed. To manage Python yourself, install Python 3.11 from python.org first. Conda-based Python installations are skipped. Opening the device does not run the installer automatically.
4. **Load the device.** In Live, drag `w1_hit.amxd` from the installed folder onto a MIDI track **before** a Drum Rack or instrument.

**macOS installer will not open?** Open Terminal, type `bash ` with a trailing space, drag `install_mac.command` into Terminal, and press Return. The path is handled correctly even when it contains spaces.


</details>

## Make your first pattern

1. Create an **eight-bar MIDI clip in 4/4** on the device's track and open it in Clip View. Duplicate an existing clip before experimenting.
2. Enable **Voice Select**, then send the desired drum note into the device from a MIDI keyboard or Live's computer MIDI keyboard. Enable the track's MIDI input/monitoring as needed. Voice Select turns off after the note; without a selection, the target is MIDI note **36**.
3. For a starting point, set **Variation** to **0.30**, **Iterations** to **8**, and **Temperature** to **0.85**. Leave **Lock Seed** off for a new seed, or turn it on to reuse the previous seed.
4. Click the large **center circle** to generate. Wait for generation to finish, then play the clip in Live to hear it through your instrument.

The seed comes from a random pitch lane in the bundled MIDI files, **not from the clip you selected in Live**. The selected Live clip receives the result. No MIDI import or model setup is needed for the bundled device.

**Generation replaces the target pitch lane**, including its existing notes between beats 0 and 9999. Other pitches remain unchanged. The result starts at beat zero and spans 128 sixteenth-note steps (eight bars of 4/4); the device does not extend the clip loop for you. A sparse seed can produce an empty rhythm and clear the target lane.

## Controls

| Control | What it does |
| --- | --- |
| Variation | Sets how much of the seed can change. |
| Temperature | Controls sampling randomness. |
| Iterations | Sets the number of refinement passes. |
| Voice Select | Uses the next incoming drum note to choose the output pitch. |
| Lock Seed | Reuses the previous seed rhythm; it does not freeze the generated output. |
| Center circle | Generates a rhythm and writes it to the current MIDI clip. |

![W1 Hit controls](assets/images/w1_hit_annotated.png)

## Your MIDI files

Factory seeds remain in `W1_Hit/w1_hit_infer/MIDI/` and may be replaced by an update. Put your own `.mid` or `.midi` files in the separate personal folder:

- **macOS:** `~/Library/Application Support/W1 Hit/MIDI/`
- **Windows:** `%LOCALAPPDATA%\W1 Hit\MIDI\`

Normal generation reads both factory and personal MIDI seeds, including subfolders. The selected Live clip is still the output destination, not a seed. The seed cache also lives outside the device, so updates preserve Lock Seed history. Advanced users can override the personal-data root with `W1_HIT_USER_DATA`.

Before updating an older installation, the installer compares its factory MIDI manifest with the old MIDI folder. Unknown or modified files are copied to the personal folder. Colliding filenames are preserved with a hash suffix. A full backup of the previous device is retained in a hidden `.W1_Hit-backup-…` sibling folder in the User Library. Keep it until you verify the update; it can occupy substantial disk space because it includes the old runtime. Existing personal MIDI is never replaced or removed by this installer.

**Manual replacement of the device folder cannot preserve files already deleted before running the installer. Back up your old MIDI folder before manually replacing it.**

## Troubleshooting

| Problem | What to check |
| --- | --- |
| Missing Python or dependency error | Rerun the installer in the same `W1_Hit` folder as the device. Keep the scripts, model, and MIDI folders together. |
| Python installation fails | Install Python 3.11 from python.org and rerun the installer. On Windows, enable **Add python.exe to PATH**. The installers skip Conda-based Python installations. |
| No notes appear | Select an editable MIDI clip in Clip View and check the target pitch. An empty generated rhythm is also possible; try another seed with Lock Seed off. |
| Notes appear but there is no sound | Check the instrument/Drum Rack, the selected drum pitch, and the clip's loop length. Play the clip to hear the generated notes. |
| Voice Select does not respond | Check that the track receives MIDI and that notes reach W1 Hit. |
| It stopped working after moving folders/computers | Rerun the installer at the final location. Do not transfer an installed `.venv` between computers. |

For detailed errors, open the device's Max editor and the **Max Console**.

The macOS installer and generation workflow were tested in Live 12.4.6. The device also loaded in Live 11.3.43. Windows installation remains untested.

<details>
<summary>Training and development</summary>

W1 Hit uses a Temporal Convolutional Network (TCN) on eight-bar, sixteenth-note MIDI grids. Each pitch lane provides a single-voice sample with hit and velocity data.

- `Max MIDI Effect/W1_Hit/` contains the complete device runtime, installers, model, and MIDI seeds.
- `HitGenerator/hit_generator.ipynb` contains the training workflow. Run its training cells with your MIDI dataset.
- `Max MIDI Effect/W1_Hit/w1_hit_infer/Loader/models/` holds the inference model. To use your own compatible checkpoint, leave only the model you intend to use there. The loader picks the first `.pt` filename in sorted order and builds `SingleVoiceTCN` from its saved configuration.
- `Max MIDI Effect/W1_Hit/w1_hit_infer/MIDI/` holds the bundled seed MIDI files.
- `scripts/package_release.py` builds the complete release ZIP: `python3 scripts/package_release.py`.

The release package includes the device, runtime source, model, MIDI seeds, installers, README, and license. It excludes local virtual environments, seed caches, notebook checkpoints, and OS metadata. On maxforlive.com, use an **external/reference download** listing linking to the release ZIP; the `.amxd` alone omits required files. See the site's [distribution rules](https://maxforlive.com/library/zip.php).

Contributions, issues, and suggestions are welcome.

</details>

Created by W1NGY. Free and open source under the [MIT license](https://github.com/david-a-campbell/W1_Hit/blob/main/LICENSE).

## Automated installers and signing

`.github/workflows/installers.yml` builds offline installers on three native GitHub runners: macOS Apple Silicon, macOS Intel, and Windows x64. Each build checks the packaged inference runtime without generating music, then tests a temporary install and upgrade, including personal-MIDI preservation. It never installs into the runner's actual User Library.

- **Test builds:** Actions → Build W1 Hit installers → Run workflow → enter a version. Download the artifacts from that workflow run.
- **Release builds:** publishing a versioned GitHub release triggers the builds and attaches the installers and SHA-256 files to that release.
- **Local build:** install Python 3.11, `numpy<2`, `mido`, `torch==2.2.2`, and `pyinstaller>=6.11,<7`, then run `python packaging/build_installers.py --version 1.1.0` on the target OS. Windows builders should use PyTorch's CPU wheel index to avoid bundling CUDA dependencies.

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
