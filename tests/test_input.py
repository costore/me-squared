"""Exercise the read-only path, including bad photos and absent poses."""
import unittest
import tempfile
from pathlib import Path
import importlib.util
import hashlib


class TestInput(unittest.TestCase):
    def test_recursive_load_preserves_exif_file(self):
        self.assertIsNotNone(importlib.util.find_spec("scripts.analyze_photos"))
        from scripts.analyze_photos import discover, decode
        from PIL import Image
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root) / "portrait"
            folder.mkdir()
            file = folder / "a.JpEG"
            exif = Image.Exif()
            exif[274] = 6
            Image.new("RGB", (20, 10), "red").save(file, exif=exif)
            check = hashlib.sha256(file.read_bytes()).digest()
            (folder / "ignored.txt").write_text("unrelated")
            self.assertEqual(discover(Path(root)), [file])
            image, _ = decode(file)
            self.assertEqual(image.shape, (20, 10, 3))
            self.assertGreater(image[0, 0, 0], 245)
            self.assertEqual(hashlib.sha256(file.read_bytes()).digest(), check)

    def test_no_invented_profile(self):
        self.assertIsNotNone(importlib.util.find_spec("scripts.analyze_photos"))
        from scripts.analyze_photos import choose
        rec = lambda n, y, q: dict(file=n, yaw_deg=y, geometry_score=q, texture_score=q)
        selection = choose([rec("a", -4, .65), rec("b", 1, .9), rec("c", 45, .7),
                            {"file": "bad", "error": "corrupt"}])
        self.assertEqual(selection["front"], "b")
        self.assertIsNone(selection["profile_positive"])
        self.assertIsNone(selection["profile_negative"])
        self.assertEqual(selection["oblique_positive"], "c")

    def test_environment_probe_reads_local_cpu_memory(self):
        self.assertIsNotNone(importlib.util.find_spec("scripts.check_environment"))
        from scripts.check_environment import probe_host
        env = probe_host()
        self.assertTrue(env["cpu"])
        self.assertGreater(env["memory_bytes"], 0)
        self.assertGreaterEqual(env["logical_cores"], 1)

    def test_reject_corrupt_download(self):
        self.assertIsNotNone(importlib.util.find_spec("scripts.bootstrap"))
        from scripts.bootstrap import valid
        with tempfile.TemporaryDirectory() as root:
            file = Path(root) / "weights"
            correct = hashlib.sha256(b"weights").hexdigest()
            self.assertFalse(valid(file, correct))
            file.write_bytes(b"weights")
            self.assertTrue(valid(file, correct))
            file.write_bytes(b"partial")
            self.assertFalse(valid(file, correct))
