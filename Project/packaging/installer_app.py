"""Small native-window installer; dependencies are already inside the payload."""
from pathlib import Path
from contextlib import contextmanager
import json
import os
import sys
import subprocess
import tarfile
import tempfile
import threading

if getattr(sys, 'frozen', False):
    RESOURCES = Path(sys._MEIPASS)
else:
    RESOURCES = Path(__file__).resolve().parent
from installer_core import DEVICE_FILE, install, library_candidates, validate_payload


@contextmanager
def installer_payload():
    archive = RESOURCES / 'payload.tar.gz'
    if archive.is_file():
        with tempfile.TemporaryDirectory(prefix='w1-hit-payload-') as temp:
            with tarfile.open(archive, 'r:gz') as bundle:
                bundle.extractall(temp, filter='data')
            yield validate_payload(Path(temp) / 'W1_Hit')
    else:
        yield validate_payload(RESOURCES / 'payload')


def self_test():
    with installer_payload() as payload, tempfile.TemporaryDirectory(prefix='W1 Hit installer test ') as temp:
        os.environ['W1_HIT_USER_DATA'] = str(Path(temp) / 'personal')
        library = Path(temp) / 'User Library'
        library.mkdir()
        first = install(payload, library)
        assert (Path(first['device']) / DEVICE_FILE).is_file()
        custom = Path(first['device']) / 'w1_hit_infer/MIDI/user-added.mid'
        assert custom.parent.with_suffix('.zip').is_file()
        custom.parent.mkdir()
        custom.write_bytes(b'private user seed for migration test')
        result = install(payload, library)
        assert (Path(result['user_midi']) / custom.name).read_bytes() == b'private user seed for migration test'
        parent = Path(result['device']).parent
        assert not list(parent.glob('.W1_Hit-*'))
        assert not custom.parent.exists()
        runtime = Path(result['device']) / 'runtime/w1-hit-inference' / ('w1-hit-inference.exe' if sys.platform == 'win32' else 'w1-hit-inference')
        env = dict(os.environ)
        env.pop('W1_HIT_DEVICE_ROOT', None)
        check = subprocess.run([str(runtime), '--self-test'], env=env, capture_output=True, text=True)
        if check.returncode:
            raise RuntimeError('Installed runtime failed its model-loading check:\n' + check.stderr)
        report = json.loads(check.stdout)
        assert Path(report['device_root']).resolve() == Path(result['device']).resolve()
        if sys.platform == 'darwin':
            for framework in runtime.parent.rglob('*.framework'):
                verified = subprocess.run(['codesign', '--verify', '--deep', '--strict', str(framework)], capture_output=True, text=True)
                if verified.returncode:
                    raise RuntimeError('Installed framework signature is invalid:\n' + verified.stderr)
        print(json.dumps({'ok': True, 'install_upgrade_migration': True, 'installed_runtime': True}))


def main():
    if '--self-test' in sys.argv:
        self_test()
        return
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    root = tk.Tk()
    root.title('Install W1 Hit')
    root.geometry('640x310')
    frame = ttk.Frame(root, padding=22)
    frame.pack(fill='both', expand=True)
    ttk.Label(frame, text='Install W1 Hit', font=('', 22, 'bold')).pack(anchor='w')
    ttk.Label(frame, text='Close Ableton Live first. Choose its User Library below.\nPython and dependencies are included; no separate setup is needed.').pack(anchor='w', pady=12)
    candidates = library_candidates()
    folder = tk.StringVar(value=str(candidates[0]))
    row = ttk.Frame(frame)
    row.pack(fill='x')
    box = ttk.Combobox(row, textvariable=folder, values=[str(p) for p in candidates])
    box.pack(side='left', fill='x', expand=True)
    ttk.Button(row, text='Browse…', command=lambda: folder.set(filedialog.askdirectory(title='Choose Ableton User Library') or folder.get())).pack(side='right')
    status = tk.StringVar(value='Personal MIDI is stored separately and preserved during updates.')
    ttk.Label(frame, textvariable=status, wraplength=590).pack(anchor='w', pady=16)
    results = []
    def worker(destination):
        try:
            with installer_payload() as payload:
                results.append((True, install(payload, destination)))
        except Exception as exc: results.append((False, str(exc)))
    def poll():
        if not results:
            root.after(100, poll)
            return
        ok, result = results.pop()
        button.configure(state='normal')
        if ok:
            status.set(f'Installed. Load {DEVICE_FILE} in Ableton Live.\nPersonal MIDI: ' + result['user_midi'])
            messagebox.showinfo('W1 Hit installed', f'Installation complete. Your MIDI files are preserved.\n\nOpen {DEVICE_FILE} in Ableton Live.\n' + result['device'])
            root.destroy()
        else:
            status.set('Installation did not complete.')
            messagebox.showerror('Installation error', result)
    def begin():
        button.configure(state='disabled')
        status.set('Installing… Please keep this window open.')
        threading.Thread(target=worker, args=(folder.get(),), daemon=True).start()
        root.after(100, poll)
    button = ttk.Button(frame, text='Install / Update', command=begin)
    button.pack(anchor='e')
    root.mainloop()


if __name__ == '__main__':
    main()
