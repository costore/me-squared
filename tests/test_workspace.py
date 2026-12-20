"""Test the installed command without downloading models or running Blender."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

PACKAGE = Path(__file__).resolve().parents[1]


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home = Path(folder.name)
        self.root = self.home / "run"
        self.photos = self.home / "photos"
        self.photos.mkdir()
        (self.photos / "样本 1.jpg").write_bytes(b"test data")
        (self.photos / "note.txt").touch()

    def cli(self, *args, error=False):
        env = dict(os.environ, PORTRAIT_RUN_DIR="/invalid", PYTHONPATH="/invalid")
        process = subprocess.run([PACKAGE / "me", *args], cwd=self.home,
                                 capture_output=True, text=True, env=env)
        self.assertEqual(process.returncode, 2 if error else 0, process.stderr)
        return process.stderr if error else process.stdout

    def init(self, *flags):
        return json.loads(self.cli("init", "run", "--input", "photos", *flags))

    def test_default_input_is_callers_assets(self):
        assets = self.home / "assets"
        (assets / "side").mkdir(parents=True)
        (assets / "front.JPG").write_bytes(b"front")
        (assets / "side/right.png").write_bytes(b"right")
        (assets / "notes.txt").touch()
        result = json.loads(self.cli("init", "runs/portrait"))
        self.assertEqual(result["photos"], 2)
        copied = self.home / "runs/portrait/assets"
        self.assertEqual((copied / "front.JPG").read_bytes(), b"front")
        self.assertEqual((copied / "side/right.png").read_bytes(), b"right")
        self.assertFalse((copied / "notes.txt").exists())

    def test_explicit_input_overrides_assets(self):
        (self.home / "assets").mkdir()
        (self.home / "assets/unused.jpg").touch()
        self.assertEqual(self.init()["photos"], 1)
        self.assertFalse((self.root / "assets/unused.jpg").exists())
        self.assertTrue((self.root / "assets/样本 1.jpg").is_file())

    def test_missing_or_empty_assets_does_not_fall_back(self):
        assets = self.home / "assets"
        for empty in (False, True):
            if empty:
                assets.mkdir()
            self.assertIn(str(assets), self.cli("init", "run", error=True))
            self.assertFalse(self.root.exists())

    def test_isolated_copy_resume_and_input_change(self):
        self.assertEqual(self.init()["photos"], 1)
        self.assertTrue((self.root / "scripts/pipeline.py").is_file())
        for name in ("assets/note.txt", "configs/annotations", "configs/optical-targets",
                     "models", ".venv", "checkpoints", "outputs"):
            self.assertFalse((self.root / name).exists())
        self.assertIn("新目录", self.cli("init", "run", "--input", "photos", error=True))
        self.assertEqual(json.loads(self.cli("status", "run"))["completed"], 0)
        self.assertFalse((self.root / "checkpoints").exists())
        script = self.root / "run_pipeline.sh"
        script.write_text('echo "$PWD|$PORTRAIT_RUN_DIR|$PORTRAIT_DEVICE|${PYTHONPATH:-}|$*"\n')
        flags = ("run", "run", "--cpu", "--offline", "--to", "photos")
        for _ in range(2):
            self.assertEqual(self.cli(*flags).strip(), f"{self.root}|{self.root}|CPU||--to photos --offline")
        (self.root / "assets/样本 1.jpg").write_bytes(b"changed")
        self.assertEqual((self.photos / "样本 1.jpg").read_bytes(), b"test data")
        self.assertIn("已改变", self.cli(*flags, error=True))

    def test_reuse_locks_and_offline_mode(self):
        base = self.home / "installed"
        for name in (".venv/bin/python", ".tools/blender", "models/face_landmarker.task",
                     ".cache/ict.zip", ".cache/private.bin", "assets/old.jpg"):
            p = base / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.touch()
        for lock, tag in (("requirements.lock", ".portrait-lock"),
                          ("requirements-iris.txt", ".portrait-iris-lock")):
            (base / ".venv" / tag).write_bytes((PACKAGE / "pipeline" / lock).read_bytes())
        self.init("--reuse", "installed")
        self.assertTrue((self.root / "models").is_symlink())
        self.assertFalse((self.root / ".cache/private.bin").exists())
        self.assertFalse((self.root / "assets/old.jpg").exists())
        (self.root / "run_pipeline.sh").write_text('echo "$*"\n')
        self.assertEqual(self.cli("run", "run", "--list").strip(), "--list --offline")
        (self.root / "requirements.lock").write_text("changed")
        self.assertIn("依赖锁", self.cli("run", "run", error=True))

    def test_no_overlapping_inputs_or_legacy_run(self):
        self.cli("init", "photos/new", "--input", "photos", error=True)
        self.cli("init", "run", "--input", "photos", "--reuse", "missing", error=True)
        self.assertFalse(self.root.exists())
        self.assertIn("me init", self.cli("run", "photos", error=True))
        self.cli("status", "missing", error=True)
        self.assertFalse((self.home / "missing").exists())

    def test_stale_further_stages_are_ignored(self):
        stages = self.root / "checkpoints/stages.json"
        stages.parent.mkdir(parents=True)
        stages.write_text(json.dumps({"photos": {"status": "complete"},
                                     "fit": {"status": "running"},
                                     "report": {"status": "complete", "summary": {"selected": "old"}}}))
        status = json.loads(self.cli("status", "run"))
        self.assertEqual((status["completed"], status["pending"], status["selected"]), (1, "fit", None))
        self.assertNotIn("iterations", status)

    def test_status_separates_same_camera_lineage_and_studio(self):
        stages = self.root / "checkpoints/stages.json"
        stages.parent.mkdir(parents=True)
        table = self.root / "reports/iterations.csv"
        table.parent.mkdir()
        table.write_text("name,selected,accepted\nbase,True,True\nside,False,True\n"
                         "intermediate,True,False\nwinner,True,True\n", encoding="utf-8-sig")
        stages.write_text(json.dumps({
            "feedback": {"status": "complete", "summary": {"renders": 1}},
            "report": {"status": "complete",
                       "products": {"reports/iterations.csv": {
                           "sha256": hashlib.sha256(table.read_bytes()).hexdigest()}},
                       "summary": {"selected": "winner", "versions": 4, "studio": 7}},
        }))
        self.assertEqual(json.loads(self.cli("status", "run"))["iterations"], {
            "initial_feedback": 1, "same_view": 4, "accepted": 3, "rejected": 1,
            "lineage": 3, "studio": 7})
        table.write_text("changed")
        self.assertIn("迭代", self.cli("status", "run", error=True))
