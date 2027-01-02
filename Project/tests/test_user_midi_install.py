import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from zipfile import ZipFile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'packaging'))
sys.path.insert(0, str(ROOT / 'Max MIDI Effect/W1_Hit/w1_hit_infer'))
from installer_core import install, preserve_midi, library_candidates
from user_data import seed_files, seed_pool, user_midi_dir


def payload(root):
    p = root / 'payload'
    for name in ['W1 HIT v2.amxd', 'w1_hit.js', 'clipcmd_to_live.js', 'install/bundled-midi-manifest.json']:
        file = p / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text('{}' if file.suffix == '.json' else 'device')
    (p / 'w1_hit_infer/Loader/models').mkdir(parents=True)
    (p / 'w1_hit_infer/MIDI').mkdir()
    return p


class UserMidiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.env = patch.dict(os.environ, {'W1_HIT_USER_DATA': str(self.root / 'personal')})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def test_archive_and_personal_seeds_without_extraction(self):
        package = payload(self.root)
        bundled = package / 'w1_hit_infer/MIDI'
        bundled.rmdir()
        with ZipFile(bundled.with_suffix('.zip'), 'w') as z:
            z.writestr('folder/beat.MID', b'factory')
            z.writestr('notes.txt', b'ignore')
        library = self.root / 'User Library'
        library.mkdir()
        installed = Path(install(package, library)['device']) / 'w1_hit_infer/MIDI'
        personal = user_midi_dir() / 'beat.midi'
        personal.write_bytes(b'personal')
        with seed_pool(installed) as files:
            self.assertEqual(sorted(f.read_bytes() for f in files), [b'factory', b'personal'])
        self.assertFalse(installed.exists())
        with seed_pool(installed, str(user_midi_dir())) as files:
            self.assertEqual(files, [personal])

    def test_default_seed_pool_includes_bundled_and_external_personal_midi(self):
        bundled = self.root / 'bundled'
        bundled.mkdir()
        (bundled / 'factory.mid').write_bytes(b'factory')
        user_midi_dir().mkdir(parents=True)
        (user_midi_dir() / 'my.MIDI').write_bytes(b'personal')
        (user_midi_dir() / 'notes.txt').write_text('ignore')
        self.assertEqual(set(seed_files(bundled)), {bundled / 'factory.mid', user_midi_dir() / 'my.MIDI'})
        self.assertEqual(seed_files(bundled, str(user_midi_dir())), [user_midi_dir() / 'my.MIDI'])

    def test_legacy_unknown_and_modified_seeds_preserved_with_collision_handling(self):
        old = self.root / 'old'
        midi = old / 'w1_hit_infer/MIDI'
        midi.mkdir(parents=True)
        for name, data in [('factory.mid', b'original'), ('modified.mid', b'edited'), ('mine.mid', b'mine')]:
            (midi / name).write_bytes(data)
        user_midi_dir().mkdir(parents=True)
        (user_midi_dir() / 'mine.mid').write_bytes(b'existing personal seed')
        manifest = {'factory.mid': hashlib.sha256(b'original').hexdigest(), 'modified.mid': 'previous hash'}
        copied = preserve_midi(old, manifest)
        self.assertEqual(len(copied), 2)
        self.assertFalse((user_midi_dir() / 'factory.mid').exists())
        self.assertEqual((user_midi_dir() / 'modified.mid').read_bytes(), b'edited')
        self.assertEqual((user_midi_dir() / 'mine.mid').read_bytes(), b'existing personal seed')
        self.assertTrue(any(p.read_bytes() == b'mine' for p in user_midi_dir().glob('mine-migrated-*.mid')))
        self.assertEqual(preserve_midi(old, manifest), [])

    def test_upgrade_preserves_personal_files_and_removes_old_device(self):
        p = payload(self.root)
        library = self.root / 'custom external User Library'
        library.mkdir()
        first = install(p, library)
        target = Path(first['device'])
        custom = target / 'w1_hit_infer/MIDI/custom.mid'
        custom.write_bytes(b'personal')
        (target / 'w1_hit.js').write_text('old version')
        (p / 'w1_hit_infer/MIDI').rmdir()
        with ZipFile(p / 'w1_hit_infer/MIDI.zip', 'w') as z:
            z.writestr('seed.mid', b'factory')
        install(p, library)
        self.assertEqual((user_midi_dir() / 'custom.mid').read_bytes(), b'personal')
        self.assertFalse(custom.parent.exists())
        self.assertTrue(custom.parent.with_suffix('.zip').is_file())
        self.assertEqual(list(target.parent.iterdir()), [target])
        self.assertEqual((target / 'w1_hit.js').read_text(), 'device')
        self.assertEqual(json.loads((self.root / 'personal/last-install.json').read_text())['device'], str(target))

    def test_v1_and_mixed_upgrades_archive_legacy_device_once(self):
        p = payload(self.root)
        library = self.root / 'Library'
        library.mkdir()
        target = Path(install(p, library)['device'])
        self.assertEqual([f.name for f in target.glob('*.amxd')], ['W1 HIT v2.amxd'])
        old = target / 'w1_hit.amxd'
        (target / 'W1 HIT v2.amxd').rename(old)
        for _ in range(2):
            old.write_bytes(b'original device')
            install(p, library)
            self.assertFalse(old.exists())
            backups = list((self.root / 'personal/Backups').rglob('w1_hit.amxd'))
            self.assertEqual([file.read_bytes() for file in backups], [b'original device'])
            self.assertEqual((target / 'W1 HIT v2.amxd').read_bytes(), b'device')

    def test_unrelated_folder_is_not_removed(self):
        p = payload(self.root)
        library = self.root / 'Library'
        target = library / 'Presets/MIDI Effects/Max MIDI Effect/W1_Hit'
        target.mkdir(parents=True)
        (target / 'notes.txt').write_text('keep')
        with self.assertRaisesRegex(RuntimeError, 'Cannot identify'):
            install(p, library)
        self.assertEqual((target / 'notes.txt').read_text(), 'keep')

    def test_failed_swap_restores_old_device(self):
        p = payload(self.root)
        library = self.root / 'Library'
        library.mkdir()
        first = install(p, library)
        target = Path(first['device'])
        (target / 'w1_hit.js').write_text('original')
        rename = Path.rename
        def fail_new(path, destination):
            if path.name == 'W1_Hit' and path.parent.name.startswith('.w1-hit-install-'):
                raise OSError('disk error')
            return rename(path, destination)
        with patch.object(Path, 'rename', fail_new):
            with self.assertRaisesRegex(OSError, 'disk error'):
                install(p, library)
        self.assertEqual((target / 'w1_hit.js').read_text(), 'original')

    def test_install_preserves_signed_framework_layout(self):
        p = payload(self.root)
        framework = p / 'runtime/w1-hit-inference/_internal/Python.framework'
        version = framework / 'Versions/3.11'
        version.mkdir(parents=True)
        (version / 'Python').write_bytes(b'signed library')
        (framework / 'Versions/Current').symlink_to('3.11', target_is_directory=True)
        (framework / 'Python').symlink_to('Versions/Current/Python')
        library = self.root / 'Library'
        library.mkdir()
        result = install(p, library)
        installed = Path(result['device']) / framework.relative_to(p)
        self.assertTrue((installed / 'Versions/Current').is_symlink())
        self.assertTrue((installed / 'Python').is_symlink())
        self.assertEqual((installed / 'Python').read_bytes(), b'signed library')

    def test_missing_library_does_not_create_wrong_installation(self):
        with self.assertRaisesRegex(RuntimeError, 'existing Ableton'):
            install(payload(self.root), self.root / 'missing')

    def test_read_custom_library_from_live_configuration(self):
        custom = self.root / 'External/User Library'
        custom.mkdir(parents=True)
        cfg = self.root / 'Library/Preferences/Ableton/Live 12.0/Library.cfg'
        cfg.parent.mkdir(parents=True)
        cfg.write_text(f'<Ableton><UserLibrary><LibraryProject><ProjectPath Value="{custom.parent}"/><ProjectName Value="User Library"/></LibraryProject></UserLibrary></Ableton>')
        with patch('pathlib.Path.home', return_value=self.root), patch('sys.platform', 'darwin'):
            self.assertEqual(library_candidates()[0], custom)


if __name__ == '__main__':
    unittest.main()
