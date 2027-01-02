"""Per-user installation with safe legacy MIDI migration and rollback."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import sys
import tempfile
import uuid
from zipfile import ZipFile
import xml.etree.ElementTree as ET

REPO = Path(__file__).resolve().parents[1]
DEVICE_FILE = 'W1 HIT v2.amxd'
LEGACY_DEVICE_FILE = 'w1_hit.amxd'
# Frozen installer bundles this shared module beside the payload.
SHARED = REPO / 'Max MIDI Effect/W1_Hit/w1_hit_infer'
if SHARED.is_dir():
    sys.path.insert(0, str(SHARED))
from user_data import user_data_dir, user_midi_dir


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def default_library():
    if sys.platform == 'win32':
        import ctypes
        from ctypes import wintypes
        buf = ctypes.create_unicode_buffer(32768)
        # CSIDL_PERSONAL respects redirected Documents, including OneDrive.
        result = ctypes.windll.shell32.SHGetFolderPathW(None, 5, None, 0, buf)
        if result != 0:
            raise RuntimeError('Cannot find Documents. Please choose your User Library.')
        return Path(buf.value) / 'Ableton/User Library'
    return Path.home() / 'Music/Ableton/User Library'


def library_candidates():
    prefs = (Path.home() / 'Library/Preferences/Ableton' if sys.platform == 'darwin'
             else Path(os.environ.get('APPDATA', Path.home() / 'AppData/Roaming')) / 'Ableton')
    candidates = []
    configs = list(prefs.glob('Live */Library.cfg')) if prefs.exists() else []
    for cfg in sorted(configs, key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            root = ET.parse(cfg).getroot()
            for project in root.findall('.//UserLibrary/LibraryProject'):
                path, name = project.find('ProjectPath'), project.find('ProjectName')
                if path is not None and name is not None:
                    candidate = Path(path.get('Value', '')) / name.get('Value', '')
                    if candidate.is_dir() and candidate not in candidates:
                        candidates.append(candidate)
        except (OSError, ET.ParseError):
            continue
    fallback = default_library()
    if fallback not in candidates:
        candidates.append(fallback)
    return candidates


def validate_payload(payload):
    payload = Path(payload)
    for name in [DEVICE_FILE, 'w1_hit.js', 'clipcmd_to_live.js', 'install/bundled-midi-manifest.json',
                 'w1_hit_infer/Loader/models']:
        if not (payload / name).exists():
            raise RuntimeError(f'Incomplete installer payload: {name}')
    seeds = payload / 'w1_hit_infer/MIDI.zip'
    if seeds.is_file():
        with ZipFile(seeds) as archive:
            if not archive.namelist() or archive.testzip() is not None:
                raise RuntimeError('Invalid bundled MIDI archive')
    elif not seeds.with_suffix('').is_dir():
        raise RuntimeError('Missing bundled MIDI')
    return payload


def preserve_midi(old_device, manifest):
    """Copy unknown/modified seeds out before replacing installer-owned content."""
    source = Path(old_device) / 'w1_hit_infer/MIDI'
    if not source.exists():
        return []
    destination = user_midi_dir().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    copied = []
    for path in source.rglob('*'):
        if path.is_symlink() or not path.is_file() or path.suffix.lower() not in ('.mid', '.midi'):
            continue
        relative = path.relative_to(source)
        if manifest.get(relative.as_posix()) == digest(path):
            continue
        target = destination / relative
        if target.exists():
            if target.is_file() and not target.is_symlink() and digest(target) == digest(path):
                continue
            target = target.with_name(f'{target.stem}-migrated-{digest(path)[:16]}{target.suffix}')
            if target.exists():
                if target.is_file() and not target.is_symlink() and digest(target) == digest(path):
                    continue
                raise RuntimeError(f'Migration name conflict: {target}')
        target.parent.mkdir(parents=True, exist_ok=True)
        # Refuse symlinked destination paths rather than overwriting outside user storage.
        if any(p.is_symlink() for p in [target, *target.parents]):
            raise RuntimeError(f'Unsafe migration destination: {target}')
        shutil.copy2(path, target)
        copied.append(str(target))
    return copied


def archive_legacy_device(target):
    """Keep the v1 patch available for relinking outside Live's device browser."""
    legacy = target / LEGACY_DEVICE_FILE
    if legacy.is_symlink() or not legacy.is_file():
        return None
    checksum = digest(legacy)
    folder = user_data_dir() / 'Backups' / ('v1-' + checksum[:16])
    folder.mkdir(parents=True, exist_ok=True)
    backup = folder / LEGACY_DEVICE_FILE
    if not backup.exists():
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            staged = Path(temp) / LEGACY_DEVICE_FILE
            shutil.copy2(legacy, staged)
            staged.replace(backup)
    if backup.is_symlink() or digest(backup) != checksum:
        raise RuntimeError(f'Cannot verify the previous W1 Hit device backup: {backup}')
    return backup


def install(payload, library):
    payload = validate_payload(payload)
    library = Path(library).expanduser().resolve()
    if not library.is_dir():
        raise RuntimeError('Choose your existing Ableton User Library folder.')
    parent = library / 'Presets/MIDI Effects/Max MIDI Effect'
    parent.mkdir(parents=True, exist_ok=True)
    target = parent / 'W1_Hit'
    if target.is_symlink():
        raise RuntimeError('The existing W1_Hit device is a symlink. Choose its actual library.')
    if target.exists():
        if not any((target / name).is_file() for name in (DEVICE_FILE, LEGACY_DEVICE_FILE)):
            raise RuntimeError(f'Cannot identify an existing W1 Hit installation in {target}')
        if any(path.resolve().is_relative_to(target.resolve()) for path in (user_data_dir(), user_midi_dir())):
            raise RuntimeError('Move personal W1 Hit data outside the device folder before updating.')
    baseline = payload / 'install/legacy-midi-manifest.json'
    manifest = json.loads((baseline if baseline.exists() else payload / 'install/bundled-midi-manifest.json').read_text())
    previous_manifest = target / 'install/bundled-midi-manifest.json'
    if previous_manifest.exists():
        manifest = json.loads(previous_manifest.read_text())
    backup = None
    stage = Path(tempfile.mkdtemp(prefix='.w1-hit-install-', dir=parent))
    try:
        # Framework symlinks are part of the signed macOS runtime layout.
        shutil.copytree(payload, stage / 'W1_Hit', symlinks=True)
        archive_legacy_device(target)
        migrated = preserve_midi(target, manifest)
        user_midi_dir().mkdir(parents=True, exist_ok=True)
        old_cache = target / 'w1_hit_infer/Loader/seed_input_cache.pt'
        new_cache = user_data_dir() / 'seed_input_cache.pt'
        if old_cache.is_file() and not old_cache.is_symlink() and not new_cache.exists():
            shutil.copy2(old_cache, new_cache)
        if target.exists():
            backup = parent / ('.W1_Hit-updating-' + uuid.uuid4().hex)
            target.rename(backup)
        try:
            (stage / 'W1_Hit').rename(target)
        except Exception:
            if backup is not None:
                backup.rename(target)
            raise
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    # Keep rollback outside stage so a failed restore cannot erase the original.
    if backup is not None:
        try:
            shutil.rmtree(backup)
        except OSError as exc:
            raise RuntimeError(f'W1 Hit was updated, but the previous version could not be removed from {backup}') from exc
    result = {'device': str(target), 'user_midi': str(user_midi_dir()), 'migrated': migrated}
    data = user_data_dir()
    data.mkdir(parents=True, exist_ok=True)
    (data / 'last-install.json').write_text(json.dumps(result, indent=2) + '\n')
    return result
