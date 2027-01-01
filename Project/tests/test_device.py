"""Check the actual Max for Live patch, including its binary container."""
import json
from pathlib import Path
import struct
import unittest


DEVICE = Path(__file__).resolve().parents[1] / 'Max MIDI Effect/W1_Hit/W1 HIT v2.amxd'


class DeviceTests(unittest.TestCase):
    def setUp(self):
        raw = DEVICE.read_bytes()
        self.assertEqual(raw[:12], b'ampf\x04\0\0\0mmmm')
        self.assertEqual(raw[24:28], b'ptch')
        self.assertEqual(struct.unpack_from('<I', raw, 28)[0], len(raw) - 32)
        self.assertEqual(raw[-1], 0)
        self.patch = json.loads(raw[32:-1])['patcher']
        self.boxes = {b['box']['id']: b['box'] for b in self.patch['boxes']}

    def test_title_and_live_colors(self):
        self.assertEqual(self.patch['title'], DEVICE.stem)
        for b in self.boxes.values():
            roles = {
                'panel': {'bgfillcolor': 'live_surface_bg'},
                'button': {'bgcolor': 'live_surface_bg', 'blinkcolor': 'live_value_arc',
                           'outlinecolor': 'live_control_fg'},
                'toggle': {'bgcolor': 'live_surface_bg', 'checkedcolor': 'live_value_arc',
                           'uncheckedcolor': 'live_control_fg_zombie'},
                'comment': {'textcolor': 'live_control_fg'},
                'live.dial': {'textcolor': 'live_control_fg'},
            }.get(b['maxclass'], {})
            for attr, token in roles.items():
                expression = b['saved_attribute_attributes'][attr]['expression']
                self.assertEqual(expression, 'themecolor.' + token, (b['id'], attr))
            if b['maxclass'] in ('button', 'toggle'):
                self.assertEqual(b['bgcolor'], self.boxes['obj-26']['bgcolor'])

    def test_device_scripts_and_signal_paths(self):
        deps = {d['name'] for d in self.patch['dependency_cache']}
        for script in ('w1_hit.js', 'clipcmd_to_live.js'):
            self.assertIn(script, deps)
            self.assertTrue((DEVICE.parent / script).is_file())
        self.assertEqual(self.boxes['obj-3']['text'], 'node.script w1_hit.js')
        self.assertEqual(self.boxes['obj-4']['text'], 'js clipcmd_to_live')
        edges = set()
        for entry in self.patch['lines']:
            line = entry['patchline']
            source, outlet = line['source']
            dest, inlet = line['destination']
            self.assertIn(outlet, range(self.boxes[source]['numoutlets']))
            self.assertIn(inlet, range(self.boxes[dest]['numinlets']))
            edges.add((source, dest))
        # MIDI through, Generate → Node → Live, Voice Select and Lock Seed.
        for path in [(1, 2), (10, 3, 8, 6, 4), (22, 15, 14, 12, 13, 3), (39, 48, 3)]:
            for a, b in zip(path, path[1:]):
                self.assertIn((f'obj-{a}', f'obj-{b}'), edges)
