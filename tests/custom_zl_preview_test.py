"""Custom ZL window: a preview still to be downloaded, over airport zones.

Runs in a subprocess: drawing those zones from a worker thread took the whole
process down with an access violation, not a Python exception.
"""

import subprocess
import sys
import textwrap
import tkinter as tk
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SCRIPT = textwrap.dedent(
    """
    import os, sys, tempfile, threading, time
    import tkinter as tk
    sys.path.insert(0, "src")
    from PIL import Image
    import O4_GUI_Utils as GUI

    lat, lon = 8, 98
    runway = [(45.0, 8.11, 98.30, 8.115, 98.33)]
    rings = GUI.AZONE.airport_rings(runway, {19: 1600.0, 18: 4350.0, 17: 14550.0})
    assert min(len(coords) for coords, _zl in rings) > 64
    GUI.CFG.zone_list = [[coords, zl, "BI"] for coords, zl in rings]

    root = tk.Tk()
    root.withdraw()
    root.default_website = tk.StringVar(value="BI")
    root.default_zl = tk.StringVar(value="16")
    root.report_callback_exception = lambda *exc: (print(exc[1]), os._exit(3))
    folder = tempfile.TemporaryDirectory()
    preview = os.path.join(folder.name, "preview.jpg")
    GUI.FNAMES.preview = lambda *args: preview
    download_threads = []

    def download(*args):
        download_threads.append(threading.current_thread())
        time.sleep(0.3)
        if MODE != "failed":
            Image.new("RGB", (1024, 1024)).save(preview)

    GUI.IMG.create_tile_preview = download
    window = GUI.Ortho4XP_Custom_ZL(root, lat, lon)
    window.preview_tile(lat, lon)
    window.preview_tile(lat, lon)  # pressed twice: still one download
    if MODE == "closed":
        window.destroy()
    end = time.time() + 1.5
    while time.time() < end:
        root.update()
        time.sleep(0.01)
    assert len(download_threads) == 1, download_threads
    assert download_threads[0] is not threading.main_thread()
    if MODE == "shown":
        assert len(window.polygon_list) == 3, window.polygon_list
        window.save_zone_list()
        assert GUI.CFG.zone_list == [[coords, zl, "BI"] for coords, zl in rings]
    elif MODE == "failed":
        assert window.polygon_list == []
    root.destroy()
    folder.cleanup()
    print("survived")
    """
)


class CustomZlPreviewTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            tk.Tk().destroy()
        except tk.TclError as exc:
            raise unittest.SkipTest(f"no display: {exc}")

    def run_window(self, mode):
        done = subprocess.run(
            [sys.executable, "-c", f"MODE = {mode!r}\n" + SCRIPT],
            cwd=ROOT, capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn("survived", done.stdout)
        self.assertNotIn("invalid command name", done.stderr)

    def test_airport_zones_drawn_after_download(self):
        self.run_window("shown")

    def test_window_closed_during_download(self):
        self.run_window("closed")

    def test_failed_download_draws_nothing(self):
        self.run_window("failed")


if __name__ == "__main__":
    unittest.main()
