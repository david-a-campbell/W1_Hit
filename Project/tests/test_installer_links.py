import importlib.util
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('installer_links', ROOT / 'scripts/update_installer_links.py')
links = importlib.util.module_from_spec(spec)
spec.loader.exec_module(links)


def release(version):
    return {
        'tag_name': 'v' + version,
        'draft': False,
        'prerelease': False,
        'assets': [
            {'name': f'W1_Hit-{version}-{suffix}', 'state': 'uploaded', 'size': 100,
             'browser_download_url': f'https://github.com/david-a-campbell/W1_Hit/releases/download/v{version}/W1_Hit-{version}-{suffix}'}
            for _, suffix, _ in links.PLATFORMS
        ],
    }


class InstallerLinksTests(unittest.TestCase):
    def test_updates_both_pages_and_keeps_readme_content(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'Project').mkdir()
            (root / 'Project/README.md').write_text((ROOT / 'README.md').read_text())
            links.refresh(release('2.0.0'), 'david-a-campbell/W1_Hit', root)
            links.refresh(release('2.0.1'), 'david-a-campbell/W1_Hit', root)
            readme = (root / 'Project/README.md').read_text()
            page = (root / 'Installers.html').read_text()
            for _, suffix, _ in links.PLATFORMS:
                filename = f'W1_Hit-2.0.1-{suffix}'
                self.assertIn(filename, readme)
                self.assertIn(filename, page)
            self.assertNotIn('W1_Hit-2.0.0-', readme + page)
            self.assertIn('Example songs created with W1 Hit', readme)
            self.assertIn('## Your MIDI files', readme)
            self.assertIn('W1 HIT v2.amxd', readme)
            self.assertIn('W1 HIT v2.amxd', page)
            self.assertIn('<!doctype html>', page)
            self.assertEqual({p.name for p in root.iterdir()}, {'Project', 'Installers.html'})
            self.assertIn('/blob/main/Project/README.md#make-your-first-pattern', page)

    def test_incomplete_release_leaves_both_pages_unchanged(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'Project').mkdir()
            original = (ROOT / 'README.md').read_text()
            (root / 'Project/README.md').write_text(original)
            (root / 'Installers.html').write_text('previous downloads')
            data = release('2.0.0')
            data['assets'].pop()
            with self.assertRaisesRegex(ValueError, 'not ready'):
                links.refresh(data, 'david-a-campbell/W1_Hit', root)
            self.assertEqual((root / 'Project/README.md').read_text(), original)
            self.assertEqual((root / 'Installers.html').read_text(), 'previous downloads')

    def test_draft_release_is_not_published_to_download_pages(self):
        data = release('2.0.0')
        data['draft'] = True
        with self.assertRaisesRegex(ValueError, 'published, stable'):
            links.refresh(data, 'david-a-campbell/W1_Hit')


if __name__ == '__main__':
    unittest.main()
