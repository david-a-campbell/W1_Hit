"""Persistent user-owned files, separate from replaceable device contents."""
from pathlib import Path
from contextlib import contextmanager
import zipfile
import os
import sys


def user_data_dir():
    if os.environ.get('W1_HIT_USER_DATA'):
        return Path(os.environ['W1_HIT_USER_DATA']).expanduser()
    if sys.platform == 'darwin':
        return Path.home() / 'Library/Application Support/W1 Hit'
    if sys.platform == 'win32':
        return Path(os.environ.get('LOCALAPPDATA', Path.home() / 'AppData/Local')) / 'W1 Hit'
    return Path(os.environ.get('XDG_DATA_HOME', Path.home() / '.local/share')) / 'W1 Hit'


def user_midi_dir():
    return user_data_dir() / 'MIDI'


def seed_files(bundled, requested='MIDI'):
    """Default reads factory and personal seeds; explicit paths override both."""
    if requested != 'MIDI':
        roots = [Path(requested).expanduser()]
    else:
        personal = user_midi_dir()
        personal.mkdir(parents=True, exist_ok=True)
        roots = [Path(bundled), personal]
    files = []
    for root in roots:
        if root.is_dir():
            files.extend(p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in ('.mid', '.midi'))
    return sorted(set(files))


@contextmanager
def seed_pool(bundled, requested='MIDI'):
    """Keep one archive open per selection and read only candidates we try."""
    archive = Path(bundled).with_suffix('.zip')
    if requested != 'MIDI' or not archive.is_file():
        yield seed_files(bundled, requested)
        return

    personal = user_midi_dir()
    personal.mkdir(parents=True, exist_ok=True)
    files = seed_files(bundled, str(personal))
    try:
        seeds = zipfile.ZipFile(archive)
    except (OSError, zipfile.BadZipFile):
        if not files:
            raise
        yield files
        return
    with seeds:
        files.extend(zipfile.Path(seeds, name) for name in seeds.namelist()
                     if name.lower().endswith(('.mid', '.midi')))
        yield files
