"""Build offline, per-user installers on the target operating system."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from package_release import build


def run(args, **kwargs):
    result = subprocess.run([str(a) for a in args], **kwargs)
    if result.returncode:
        raise RuntimeError(f'{Path(str(args[0])).name} failed (exit {result.returncode}); see output above')


def notarize(artifact):
    credentials = ['--apple-id', os.environ['APPLE_ID'], '--password', os.environ['APPLE_APP_PASSWORD'],
                   '--team-id', os.environ['APPLE_TEAM_ID']]
    result = subprocess.run(['xcrun', 'notarytool', 'submit', str(artifact), *credentials,
                             '--wait', '--output-format', 'json'], capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError('Notarization submission failed: ' + result.stderr)
    report = json.loads(result.stdout)
    print('Apple notarization:', report.get('status'), report.get('id'), flush=True)
    if report.get('status') != 'Accepted':
        run(['xcrun', 'notarytool', 'log', report['id'], *credentials])
        raise RuntimeError('Apple rejected the installer; see notarization report above')
    run(['xcrun', 'stapler', 'staple', artifact])
    run(['xcrun', 'stapler', 'validate', artifact])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', required=True)
    args = parser.parse_args()
    version = args.version.removeprefix('v')
    if not re.fullmatch(r'\d+\.\d+\.\d+(?:[-.][A-Za-z0-9.-]+)?', version):
        parser.error('Use a semantic version, e.g. 1.1.0')
    if sys.platform not in ('darwin', 'win32'):
        parser.error('Build on macOS or Windows, not by cross-compiling')
    out = ROOT / 'dist'
    out.mkdir(exist_ok=True)
    work = ROOT / 'build/installers'
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    archive = work / 'source.zip'
    build(archive)
    with ZipFile(archive) as z:
        z.extractall(work / 'source')
    payload = work / 'source/W1_Hit'
    shutil.copy2(ROOT / 'packaging/legacy-midi-manifest.json', payload / 'install/legacy-midi-manifest.json')
    infer = ROOT / 'Max MIDI Effect/W1_Hit/w1_hit_infer'
    identity = os.environ.get('MACOS_SIGN_IDENTITY', '')
    signing = ['--codesign-identity', identity] if sys.platform == 'darwin' and identity else []
    common = [sys.executable, '-m', 'PyInstaller', '--noconfirm', '--clean', '--paths', infer,
              '--specpath', work, '--workpath', work / 'pyinstaller-work']
    run(common + ['--onedir', '--name', 'w1-hit-inference', '--distpath', work / 'runtime',
                  '--exclude-module', 'tkinter', *signing, infer / 'inference.py'], cwd=ROOT)
    shutil.copytree(work / 'runtime/w1-hit-inference', payload / 'runtime/w1-hit-inference', symlinks=True)
    runtime = payload / 'runtime/w1-hit-inference' / ('w1-hit-inference.exe' if sys.platform == 'win32' else 'w1-hit-inference')
    if sys.platform == 'darwin':
        # PyInstaller signs the Python library, but its onedir framework also
        # needs its resource seal before Apple's recursive archive validation.
        for framework in sorted(runtime.parent.rglob('*.framework'), key=lambda p: len(p.parts), reverse=True):
            if framework.is_dir() and not framework.is_symlink():
                run(['codesign', '--force', '--options', 'runtime',
                     *(['--timestamp'] if identity else []), '--sign', identity or '-', framework])
                run(['codesign', '--verify', '--deep', '--strict', framework])
    with tempfile.TemporaryDirectory(prefix='w1-hit-runtime-check-') as temp:
        env = {**os.environ, 'W1_HIT_DEVICE_ROOT': str(payload), 'W1_HIT_USER_DATA': temp}
        run([runtime, '--self-test'], env=env)
    # Keep the signed runtime opaque to the installer's PyInstaller pass. If it
    # sees these binaries directly, it rewrites their dylib paths for the app
    # bundle, breaking the runtime once copied into the User Library.
    payload_archive = work / 'payload.tar.gz'
    with tarfile.open(payload_archive, 'w:gz', dereference=False) as archive:
        archive.add(payload, arcname='W1_Hit')
    # Installer itself only needs stdlib/Tk; do not freeze a second copy of torch.
    run(common + ['--windowed', '--onefile' if sys.platform == 'win32' else '--onedir',
                  '--name', 'W1 Hit Installer', '--distpath', work / 'installer',
                  '--paths', ROOT / 'packaging', '--hidden-import', 'user_data',
                  '--exclude-module', 'torch', '--exclude-module', 'numpy', '--exclude-module', 'mido',
                  '--add-data', f'{payload_archive}{os.pathsep}.', *signing,
                  ROOT / 'packaging/installer_app.py'], cwd=ROOT)
    if sys.platform == 'darwin':
        app = work / 'installer/W1 Hit Installer.app'
        run([app / 'Contents/MacOS/W1 Hit Installer', '--self-test'])
        stage = work / 'dmg'
        stage.mkdir()
        shutil.copytree(app, stage / app.name, symlinks=True)
        (stage / 'INSTALL.txt').write_text('Open W1 Hit Installer, choose your Ableton User Library, then click Install / Update.\nClose Live before updating. Personal MIDI is preserved outside the device.\n')
        artifact = out / f'W1_Hit-{version}-macOS-{platform.machine()}.dmg'
        if artifact.exists():
            artifact.unlink()
        run(['hdiutil', 'create', '-volname', 'W1 Hit Installer', '-srcfolder', stage, '-format', 'UDZO', artifact])
        if identity:
            run(['codesign', '--force', '--timestamp', '--sign', identity, artifact])
        if os.environ.get('APPLE_ID') and os.environ.get('APPLE_APP_PASSWORD') and os.environ.get('APPLE_TEAM_ID'):
            notarize(artifact)
    else:
        exe = work / 'installer/W1 Hit Installer.exe'
        run([exe, '--self-test'])
        artifact = out / f'W1_Hit-{version}-Windows-x64.exe'
        shutil.copy2(exe, artifact)
    artifact.with_suffix(artifact.suffix + '.sha256').write_bytes(f'{hashlib.sha256(artifact.read_bytes()).hexdigest()}  {artifact.name}\n'.encode('utf-8'))
    print(f'Built {artifact}')


if __name__ == '__main__':
    main()
