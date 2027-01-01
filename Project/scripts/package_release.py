"""Build the complete external-download package for maxforlive.com."""
import argparse
import hashlib
import io
import json
import subprocess
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
DEVICE = Path('Max MIDI Effect/W1_Hit')


def build(destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    files = subprocess.check_output(['git', 'ls-files', '-z', str(DEVICE)], cwd=ROOT).decode().split('\0')
    with ZipFile(destination, 'w', ZIP_DEFLATED) as archive:
        seed_root = DEVICE / 'w1_hit_infer/MIDI'
        buffer = io.BytesIO()
        manifest = {}
        with ZipFile(buffer, 'w', ZIP_DEFLATED, compresslevel=9) as seeds:
            for path in sorted(map(Path, filter(None, files))):
                if not path.is_relative_to(seed_root) or path.suffix.lower() not in ('.mid', '.midi'):
                    continue
                if any(part.startswith('.') for part in path.parts):
                    continue
                name = path.relative_to(seed_root).as_posix()
                data = (ROOT / path).read_bytes()
                seeds.writestr(name, data)
                manifest[name] = hashlib.sha256(data).hexdigest()
        if not manifest:
            raise ValueError('No factory MIDI found')
        archive.writestr('W1_Hit/w1_hit_infer/MIDI.zip', buffer.getvalue())
        for filename in sorted(filter(None, files)):
            path = Path(filename)
            if path.is_relative_to(seed_root) or path == seed_root.with_suffix('.zip'):
                continue
            if any(part.startswith('.') or part == '__pycache__' for part in path.parts):
                continue
            if path.name == 'seed_input_cache.pt' or path.suffix == '.pyc':
                continue
            archive.write(ROOT / path, Path('W1_Hit') / path.relative_to(DEVICE))
        readme = (ROOT.parent / 'README.md').read_text()
        archive.writestr('W1_Hit/README.md', readme.replace('](Project/assets/', '](https://raw.githubusercontent.com/david-a-campbell/W1_Hit/main/Project/assets/').replace(
            '](Project/', '](https://github.com/david-a-campbell/W1_Hit/blob/main/Project/'))
        archive.write(ROOT / 'LICENSE', 'W1_Hit/LICENSE.txt')
        archive.writestr('W1_Hit/install/bundled-midi-manifest.json', json.dumps(manifest, indent=2) + '\n')
    digest = hashlib.sha256(destination.read_bytes()).hexdigest()
    destination.with_suffix(destination.suffix + '.sha256').write_text(f'{digest}  {destination.name}\n')
    print(f'{destination} ({destination.stat().st_size:,} bytes)\nSHA256 {digest}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', nargs='?', default=ROOT / 'dist/W1_Hit-source.zip')
    build(parser.parse_args().destination)
