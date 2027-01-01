"""Refresh the README links and standalone download page from a complete release."""
import argparse
import html
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
PLATFORMS = [
    ('Mac with Apple Silicon (M-series)', 'macOS-arm64.dmg', 'Download for Apple Silicon'),
    ('Mac with Intel processor', 'macOS-x86_64.dmg', 'Download for Intel Mac'),
    ('Windows, Intel/AMD 64-bit', 'Windows-x64.exe', 'Download for Windows'),
]


def refresh(release, repo, root=ROOT):
    if not re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+', repo):
        raise ValueError('Invalid GitHub repository')
    tag = release['tag_name']
    match = re.fullmatch(r'v?(\d+\.\d+\.\d+(?:[-.][A-Za-z0-9.-]+)?)', tag)
    if not match or release.get('draft') or release.get('prerelease'):
        raise ValueError('Use a published, stable versioned release')
    version = match.group(1)
    assets = {asset['name']: asset for asset in release['assets']}
    links = []
    for label, suffix, button in PLATFORMS:
        name = f'W1_Hit-{version}-{suffix}'
        asset = assets.get(name)
        url = f'https://github.com/{repo}/releases/download/{tag}/{name}'
        if not asset or asset.get('state') != 'uploaded' or asset.get('size', 0) <= 0 or asset.get('browser_download_url') != url:
            raise ValueError(f'Release installer is not ready: {name}')
        links.append((label, url, button))

    root = Path(root)
    readme = root / 'Project/README.md'
    text = readme.read_text()
    table = f'| Computer | W1 Hit {version} installer |\n| --- | --- |\n'
    table += '\n'.join(f'| {label} | [{button}]({url}) |' for label, url, button in links)
    pattern = r'^\| Computer \| W1 Hit [^\n]+ installer \|\n(?:\|[^\n]*\|\n?){4}'
    updated, count = re.subn(pattern, lambda _: table + '\n', text, flags=re.M)
    if count != 1:
        raise ValueError('Expected one installer download table in Project/README.md')

    cards = '\n'.join(f'<a class="download" href="{html.escape(url, quote=True)}"><strong>{html.escape(label)}</strong><span>{html.escape(button)} ↗</span></a>' for label, url, button in links)
    page = f'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Install W1 Hit</title>
<style>
* {{ box-sizing: border-box; }}
body {{ margin: 0; background: #111516; color: #f5f7f7; font: 17px/1.6 system-ui, sans-serif; }}
main {{ max-width: 760px; margin: auto; padding: 64px 24px; }}
.brand {{ color: #00dddd; font-weight: 750; letter-spacing: .12em; }}
h1 {{ font-size: clamp(36px, 7vw, 56px); line-height: 1.1; margin: 18px 0; }}
h2 {{ margin-top: 44px; font-size: 24px; }}
.intro, .small {{ color: #afbabb; }}
.downloads {{ display: grid; gap: 12px; margin: 30px 0; }}
.download {{ display: flex; justify-content: space-between; align-items: center; gap: 16px; flex-wrap: wrap; padding: 20px; border: 1px solid #394647; border-radius: 12px; color: inherit; text-decoration: none; background: #1b2324; }}
.download span {{ color: #00dddd; }}
.download:hover {{ background: #253132; border-color: #00dddd; }}
a:focus-visible {{ outline: 3px solid #00dddd; outline-offset: 4px; }}
li {{ margin: 12px 0; }}
.small {{ font-size: 14px; }}
.small a {{ color: #b7f6f3; }}
</style>
</head>
<body><main>
<div class="brand">W1 HIT</div>
<h1>Make your next rhythm.</h1>
<p class="intro">Install W1 Hit {html.escape(version)} for Ableton Live. Choose your computer to get started.</p>
<nav class="downloads" aria-label="Installer downloads">
{cards}
</nav>
<p class="small">Requires Ableton Live 11 or newer with Max for Live. Mac requires macOS 15 or newer.</p>
<h2>Install in a few steps</h2>
<ol>
<li>Close Ableton Live.</li>
<li>Open your download. On Mac, open the disk image and launch <strong>W1 Hit Installer</strong>. On Windows, open the installer.</li>
<li>Confirm your Ableton User Library, or choose it with <strong>Browse…</strong>. Click <strong>Install / Update</strong>.</li>
<li>Click <strong>OK</strong> when it finishes. The installer closes.</li>
</ol>
<p>Everything needed to run W1 Hit is included.</p>
<h2>Open in Ableton</h2>
<p>Open <strong>User Library → Presets → MIDI Effects → Max MIDI Effect → W1_Hit</strong>. Drag <strong>W1 HIT v2.amxd</strong> onto a MIDI track before your Drum Rack or instrument. If you installed version 1, use <strong>w1_hit.amxd</strong>.</p>
<p class="small">Updating? Run the installer and select the same User Library. Your personal MIDI files are kept.</p>
<p class="small"><a href="https://github.com/{repo}/releases/latest">Release notes</a> · <a href="https://github.com/{repo}/blob/main/Project/README.md#make-your-first-pattern">Make your first pattern</a></p>
</main></body>
</html>
'''
    # Validate the entire release and README before changing either file.
    readme.write_text(updated)
    (root / 'Installers.html').write_text(page)
    return version


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release-json', type=Path, required=True)
    parser.add_argument('--repo', default='david-a-campbell/W1_Hit')
    args = parser.parse_args()
    version = refresh(json.loads(args.release_json.read_text()), args.repo)
    print(f'Updated Project/README.md and Installers.html for W1 Hit {version}')


if __name__ == '__main__':
    main()
