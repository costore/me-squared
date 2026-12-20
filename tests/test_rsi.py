"""Synthetic project ledgers exercise the same ingestion path as real renders."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import rsi
from command import parser
from workspace import init_run, sha, write


class StudyTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "run"
        self.study = self.root.parent / "eye"
        self.photo = self.root / "assets/face.jpg"
        self.photo.parent.mkdir(parents=True)
        self.photo.write_bytes(b"photo")
        for name in (*rsi.JUDGES, "scripts/pipeline.py", "configs/pipeline.json", "run_pipeline.sh"):
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("original")
        self.candidate("p0")

    def candidate(self, name, score=.8, *, rejected=False, weight=.5, landmark=1.,
                  indices=(1, 2, 3), skip_full=False, regions=None):
        products = {}

        def put(rel, data):
            path = self.root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(data, bytes):
                path.write_bytes(data)
            else:
                write(path, data)
            products[rel] = {"sha256": sha(path), "bytes": path.stat().st_size}
            return sha(path)

        photo = sha(self.photo)
        put("reports/photos.json", {"selected": ["assets/face.jpg"],
            "photos": [{"file": "assets/face.jpg", "sha256": photo}]})
        fb = f"{rsi.FB}/{name}"
        put(f"{fb}/changes.json", {"accepted": not rejected, "result": {"loss": .2}})
        put(f"{fb}/metrics.json", {"photo": "assets/face.jpg", "loss": .2,
                                  "regions": regions or {}})
        for f in ("params.json", "scene.json", "portrait.blend", "comparison.png"):
            put(f"{fb}/{f}", {})
        matched = put(f"{fb}/matched.png", name.encode())
        if not rejected:
            def evidence(base, image, ids):
                samples = [{"index": i, "sface": score, "landmarks": landmark} for i in ids]
                test = put(f"{base}/transforms/stability.json",
                           {"spec": {"photo": photo, "inputs": {name: image},
                                     "settings": {}, "weights": {}},
                            "runs": {name: {"observed": samples}}})
                return {"stability": test, "images": {name: image}}

            native = put(f"{rsi.FB}/capture_review.json", {
                "configuration": {"weight": {"identity": .8, "landmark": .2},
                                  "unit": {"identity": 1., "landmark": 10.},
                                  "maximum_regression": {"identity": .05, "landmark": .2},
                                  "significant_gain": .01, "minimum_pairs": 2},
                "evidence": evidence(rsi.NATIVE, matched, indices)})
            if not skip_full:
                full = put(f"{rsi.PLATE}/{name}/renders/reference.png", b"full" + name.encode())
                put(f"{rsi.PLATE}/{name}/comparison.png", b"comparison")
                row = {name: {"pairs": len(indices), "identity": score, "landmark": landmark}}
                put(f"{rsi.FB}/cross_scale.json", {"best": name, "prior": native,
                    "relative": {name: {"eligible": True}}, "method": "common_crop_rank",
                    "sensor": row, "full_resolution": row,
                    "settings": {"minimum_common": 2, "sensor_weight": weight, "equivalence": .005,
                                 "minimum_image_edge": 2048},
                    "evidence": evidence(rsi.PLATE, full, list(reversed(indices)))})
        write(self.root / "checkpoints/stages.json", {"review": {"status": "complete",
                                                                 "products": products}})

    def call(self, op="record", version=None, budget=10, veto=None):
        return rsi.execute(SimpleNamespace(root=self.root, study=self.study, op=op, version=version,
                          hypothesis="test", focus="eyes", budget=budget, veto=veto))

    def start(self, *flags):
        return rsi.execute(parser().parse_args(["rsi", "start", str(self.study),
                                                str(self.root), *flags]))

    def record(self, *flags):
        return rsi.execute(parser().parse_args(["rsi", "record", str(self.study),
                                                str(self.root), "--hypothesis", "test", *flags]))

    def test_switch_and_resume_keep_global_best_and_stop_after_last_focus(self):
        self.start("--focus", "eyes", "--focus", "skin")
        self.candidate("winner", .85)
        self.record()
        for i in range(5):
            self.candidate(f"miss{i}", rejected=True)
            result = self.record("--version", f"miss{i}")
        self.assertEqual((result["stop"], result["focus"], result["stalled"]), (None, "skin", 0))
        self.assertEqual(result["history"][-1]["focus"], "eyes")
        self.assertEqual(result["directions"][0]["state"], "plateau")
        self.assertEqual(result, self.call("status"))
        with self.assertRaisesRegex(ValueError, "方向"):
            self.record("--focus", "eyes")
        with self.assertRaisesRegex(ValueError, "重复"):
            self.record("--version", "miss4")
        self.candidate("better_than_baseline", .83)
        result = self.record("--focus", "skin")
        self.assertEqual((result["best"], result["stalled"]), ("winner", 1))
        self.candidate("new_best", .9)
        self.assertEqual(self.record()["stalled"], 0)
        for i in range(5):
            self.candidate(f"flat{i}", .9)
            result = self.record()
        self.assertEqual((result["stop"], result["best"], result["best_round"]),
                         ("plateau", "new_best", 8))
        self.assertEqual([d["rounds"] for d in result["directions"]], [6, 7])
        self.assertIsNone(result["next_focus"])
        with self.assertRaisesRegex(ValueError, "停止"):
            self.record()

    def test_default_plan_uses_observed_regions_and_respects_global_budget(self):
        self.candidate("observed", regions={"glasses": {"delta_e76": 22}, "beard": {"delta_e76": 6},
                                             "eyes": None, "hair": {"delta_e76": 9},
                                             "skin": {"delta_e76": 3}})
        state = self.start("--budget", "6")
        self.assertEqual([d["focus"] for d in state["directions"]],
                         ["脸型与五官比例", "头发与发际线", "皮肤材质与光照"])
        for i in range(6):
            self.candidate(f"p{i}", rejected=True)
            state = self.record("--version", f"p{i}")
        self.assertEqual((state["rounds"], state["stop"], state["focus"]),
                         (6, "round_budget", "头发与发际线"))
        self.assertIsNone(state["next_focus"])

    def test_no_default_total_cap_during_sustained_progress(self):
        self.candidate("start", .16)
        self.assertIsNone(self.start("--focus", "skin")["budget"])
        # 240 synthetic trials, each fifth one a significant improvement.
        for i in range(1, 241):
            self.candidate(f"p{i}", .16 + .015 * (i // 5))
            result = self.record()
        self.assertEqual((result["rounds"], result["best"], result["stop"]), (240, "p240", None))
        self.assertEqual(self.call("status")["directions"][0]["improvements"], 48)

    def test_duplicate_directions_cannot_reset_plateau(self):
        with self.assertRaisesRegex(ValueError, "重复"):
            self.start("--focus", "Eyes", "--focus", " eyes ")
        self.assertFalse(self.study.exists())

    def test_insufficient_probes_cannot_seed_study(self):
        self.candidate("sparse", indices=(1,))
        with self.assertRaisesRegex(ValueError, "共同裁切"):
            self.start()
        self.assertFalse(self.study.exists())

    def test_brief_cli_and_optional_groom_and_accessory_evidence(self):
        self.candidate("observed", regions={"glasses": {"delta_e76": 12}, "beard": {"delta_e76": 5}})
        path = self.root / "checkpoints/stages.json"
        ledger = rsi.load(path)
        for name, data in (("06_features/fit.json", {"glasses": True}),
                           ("07_groom/groom.json", {"beard": {"count": 500}})):
            source = self.root / "checkpoints" / name
            source.parent.mkdir()
            write(source, data)
            ledger["review"]["products"][f"checkpoints/{name}"] = {
                "sha256": sha(source), "bytes": source.stat().st_size}
        write(path, ledger)
        command = [Path(__file__).resolve().parents[1] / "me", "rsi"]
        def cli(op, *flags):
            out = subprocess.check_output([*command, op, self.study, *flags, "--brief"], text=True)
            return json.loads(out)
        initial = cli("start", self.root)
        self.assertEqual([d["focus"] for d in initial["directions"]],
                         ["脸型与五官比例", "眼镜与反光", "口周毛发与肤色"])
        self.candidate("p1", .87)
        result = cli("record", self.root, "--hypothesis", "轮廓调整", "--focus", initial["next_focus"])
        self.assertEqual(result, cli("status"))
        self.assertEqual(result["latest"]["reason"], "improved")
        self.assertNotIn("history", result)

    def test_legacy_single_focus_budget_is_preserved(self):
        self.call("start", budget=2)
        path = self.study / "000000/record.json"
        record = rsi.load(path)
        record.pop("directions", None)
        write(path, record)
        for i in (1, 2):
            self.candidate(f"legacy{i}", .8 + i * .02)
            result = self.record()
        self.assertEqual((result["focus"], result["stop"]), ("eyes", "round_budget"))

    def test_keep_winner_after_veto_and_stop_at_budget(self):
        self.call("start", budget=3)
        self.candidate("p1", .804)
        self.assertEqual(self.call()["history"][-1]["reason"], "equivalent")
        self.candidate("p2", .84, indices=(2, 3, 4))
        result = self.call()
        self.assertEqual(result["best"], "p2")
        self.assertEqual(result["history"][-1]["pairs"], 2)
        self.assertAlmostEqual(result["history"][-1]["gain"], .032)
        self.assertEqual(result["stalled"], 0)
        self.candidate("p3", .89)
        latest = self.call(veto="镜片穿模")
        self.assertEqual(latest["history"][-1]["reason"], "visual_veto")
        self.assertEqual((latest["best"], latest["stop"]), ("p2", "round_budget"))
        with self.assertRaisesRegex(ValueError, "停止"):
            self.call()

    def test_plateau_and_regression_guard(self):
        self.call("start")
        self.candidate("p1", .9, landmark=1.4)
        self.assertEqual(self.call()["history"][-1]["reason"], "regression")
        for i in range(2, 6):
            self.candidate(str(i), rejected=True)
            latest = self.call(version=str(i))
            self.assertEqual(latest["stop"], "plateau" if i == 5 else None)
        self.assertEqual(latest["best"], "p0")
        self.assertEqual(latest["stalled"], 5)

    def test_duplicate_incompatible_and_missing_evidence_do_not_count(self):
        self.call("start")
        with self.assertRaisesRegex(ValueError, "重复"):
            self.call()
        for flags in ({"weight": .8}, {"indices": (3, 4, 5)}, {"indices": (1, 1, 2)},
                      {"skip_full": True}):
            self.candidate("p1", **flags)
            with self.assertRaises(ValueError):
                self.call(version="p1")
        self.candidate("p2")
        (self.root / rsi.JUDGES[0]).write_text("changed")
        with self.assertRaisesRegex(ValueError, "评测"):
            self.call()
        self.assertEqual(self.call("status")["rounds"], 0)

    def test_source_and_evidence_integrity(self):
        result = self.call("start")
        baseline = Path(result["best_folder"])
        restored = self.root.parent / "restored"
        init_run(restored, self.photo, from_round=baseline)
        self.assertEqual((restored / "scripts/pipeline.py").read_text(), "original")
        self.assertFalse((restored / "checkpoints").exists())
        self.candidate("p1")
        (baseline / "matched.png").write_bytes(b"altered")
        with self.assertRaisesRegex(ValueError, "证据"):
            self.call()
        (baseline / "source/scripts/pipeline.py").write_text("changed")
        with self.assertRaisesRegex(ValueError, "源码"):
            init_run(self.root.parent / "bad", self.photo, from_round=baseline)
        self.assertFalse((self.root.parent / "bad").exists())

    def test_new_photo_or_corrupt_ledger_is_rejected(self):
        self.call("start")
        self.photo.write_bytes(b"different")
        with self.assertRaisesRegex(ValueError, "照片"):
            self.call()
        self.candidate("new")
        with self.assertRaisesRegex(ValueError, "跨输入"):
            self.call()
        (self.root / rsi.FB / "new/matched.png").write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "摘要"):
            self.call()
        self.assertEqual(self.call("status")["rounds"], 0)

    def test_local_rejection_cannot_seed_study(self):
        self.candidate("p1", rejected=True)
        with self.assertRaisesRegex(ValueError, "基线"):
            self.call("start", "p1")
        self.assertFalse(self.study.exists())
