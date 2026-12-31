"""
Two overlapping FOV loads must not mix their spines.

The dendrite-link page auto-loads the default FOV; switching FOV before that
finished ran two loads at once on the shared state, and FOV 5's detections were
written into FOV 1's spine_catalog.csv under new S_* ids.

Run with: python -m unittest tests.test_concurrent_fov_load -v
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from spine_annotator_backend import baseline_adapter  # noqa: E402
from spine_annotator_backend import mtp_spine_viewer as viewer  # noqa: E402
from spine_annotator_backend import multitp_linker as linker  # noqa: E402
from spine_annotator_backend import spine_catalog_store as cat  # noqa: E402

HEAD = "spine_id,x,y,z,dendrite_id\n"
TPS = ["pre", "mid", "end"]


class TestConcurrentFovLoad(unittest.TestCase):
    def setUp(self):
        self._root = Path(tempfile.mkdtemp(prefix="fov_race_"))
        self.addCleanup(shutil.rmtree, self._root, ignore_errors=True)
        self.respan = self._root / "respan"
        for tp in TPS:
            tables = self.respan / tp / "Tables"
            tables.mkdir(parents=True)
            for fov in (1, 5):
                rows = "".join(f"{i},{fov * 100 + i},{i * 10},1,1\n" for i in range(1, fov + 3))
                (tables / f"fov{fov}_detected_spines.csv").write_text(HEAD + rows)
                (self.respan / tp / f"fov{fov}.tif").write_bytes(b"")
        config = self._root / "config.json"
        config.write_text(json.dumps({
            "animal_id": "T", "workspace": str(self.respan), "fovs": [1, 5],
            "default_fov": 1, "timepoint_order": TPS,
        }))
        env = mock.patch.dict(os.environ, {"SPINE_CONFIG": str(config)})
        env.start()
        self.addCleanup(env.stop)

    def _check_overlapping(self, load):
        real = baseline_adapter.load_spines

        def slow(path):
            time.sleep(0.02)
            return real(path)

        load(1)
        load(5)
        paths = {fov: cat.catalog_path(self.respan, fov) for fov in (1, 5)}
        good = {fov: p.read_bytes() for fov, p in paths.items()}
        with mock.patch.object(baseline_adapter, "load_spines", slow):
            for step in range(8):
                errors = []

                def run(fov, delay):
                    time.sleep(delay)
                    try:
                        load(fov)
                    except Exception as exc:
                        errors.append(exc)

                threads = [
                    threading.Thread(target=run, args=(1, 0)),
                    threading.Thread(target=run, args=(5, step * 0.02)),
                ]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()
                self.assertEqual(errors, [])
                for fov, p in paths.items():
                    self.assertEqual(p.read_bytes(), good[fov], f"fov{fov} catalog changed (step {step})")

    def test_linker_loads(self):
        self._check_overlapping(linker.load_from_animal)

    def test_viewer_loads(self):
        self._check_overlapping(viewer.load_from_animal)


if __name__ == "__main__":
    unittest.main()