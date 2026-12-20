"""A local, append-only experiment notebook for the Codex outer loop.

The native search owns its selectors. This notebook compares independent runs
on the same probe indices and never rewrites the pipeline's delivery choice.
"""
from __future__ import annotations

from datetime import datetime, timezone
import fcntl
import math
from pathlib import Path
import re
import shutil
from statistics import median
from tempfile import TemporaryDirectory

from workspace import ENGINE, copy_source, load, sha, source_digest, write

FB = "checkpoints/feedback"
NATIVE = "checkpoints/39_capture_review"
PLATE = "checkpoints/40_full_scale"
PATIENCE = 5
REGIONS = {
    "skin": "皮肤材质与光照", "eyes": "眼睑与虹膜", "periocular": "眼周组织与阴影",
    "nose": "鼻翼与鼻部细节", "lips": "嘴唇与唇线", "brows": "眉毛形态与密度",
    "hair": "头发与发际线", "beard": "口周毛发与肤色", "glasses": "眼镜与反光",
}
JUDGES = ("scripts/evaluate.py", "scripts/appearance_metrics.py", "scripts/stability.py",
          "scripts/capture_review.py", "scripts/cross_scale.py", "configs/stability.json",
          "configs/appearance-metrics.json", "configs/appearance-weights.json")


def products(root):
    ledger = load(root / "checkpoints/stages.json")
    files = {}
    for row in ledger.values():
        if row["status"] != "complete":
            break  # Later entries can still refer to an earlier build.
        files.update(row["products"])
    return files


def snapshot(root, dest, version):
    """Copy only registered files; verify their hashes AFTER copying."""
    root = root.resolve()
    manifest = products(root)
    hashes = {}

    def take(rel, filename):
        src = root / rel
        receipt = manifest.get(rel)
        if (not receipt or not src.resolve().is_relative_to(root)
                or src.stat().st_size != receipt["bytes"] or not receipt["bytes"]):
            raise ValueError(f"缺少已登记的完整证据 {rel}")
        target = dest / filename
        shutil.copyfile(src, target)
        hashes[filename] = sha(target)
        if hashes[filename] != receipt["sha256"]:
            raise ValueError(f"文件与阶段摘要不一致 {rel}")
        if filename.endswith(".json"):
            return load(target)

    photos = take("reports/photos.json", "photos.json")
    sources = {p["file"]: p["sha256"] for p in photos["photos"] if "sha256" in p}
    identity = [sources[name] for name in photos["selected"]]
    if not identity:
        raise ValueError("没有已选照片")
    for name in photos["selected"]:
        path = (root / name).resolve()
        if not path.is_relative_to(root / "assets") or sha(path) != sources[name]:
            raise ValueError("输入照片与登记不一致")

    choice = None
    if f"{FB}/cross_scale.json" in manifest:
        choice = take(f"{FB}/cross_scale.json", "cross_scale.json")
        version = version or choice["best"]
    if not version or not re.fullmatch(r"[a-zA-Z0-9_-]+", version):
        raise ValueError("需完成 cross_scale，或指定已被局部验收淘汰的 --version")
    folder = f"{FB}/{version}"
    changes = take(f"{folder}/changes.json", "changes.json")
    metrics = take(f"{folder}/metrics.json", "metrics.json")
    if (metrics["photo"] != photos["selected"][0] or
            not math.isfinite(metrics["loss"]) or
            changes["result"]["loss"] != metrics["loss"]):
        raise ValueError("候选照片或实测损失不一致")
    local_rejected = changes["accepted"] is False or changes.get("local_improved") is False
    if not local_rejected and (not choice or version not in choice["relative"]
                               or changes["accepted"] is not True):
        raise ValueError("未完成两档复测，不能参与晋级")
    for name in ("matched.png", "comparison.png", "portrait.blend", "scene.json", "params.json"):
        take(f"{folder}/{name}", name)
    # These are the sources present at intake, not a claim that the ledger
    # covers every optional script used to generate an older experiment.
    archive = dest / "source"
    copy_source(root, archive)
    judges = {p: sha(archive / p) for p in JUDGES}
    observed = {"version": version, "source": str(root), "photos": identity, "hashes": hashes,
                "source_sha256": source_digest(archive), "judges": judges,
                "loss": metrics["loss"], "parent": changes.get("parent"),
                "local_rejected": local_rejected}
    # A segmentation mask over the lower face or an accessory need not mean
    # this model actually has beard curves or glasses.
    for rel, filename in (("checkpoints/06_features/fit.json", "features.json"),
                          ("checkpoints/07_groom/groom.json", "groom.json")):
        if rel in manifest:
            take(rel, filename)
    if local_rejected:
        return observed
    native = take(f"{FB}/capture_review.json", "capture_review.json")
    if choice["prior"] != hashes["capture_review.json"]:
        raise ValueError("跨分辨率评估所用的首轮记录已变化")
    take(f"{PLATE}/{version}/renders/reference.png", "full.png")
    take(f"{PLATE}/{version}/comparison.png", "full-comparison.png")
    observed["eligible"] = (choice["method"] == "common_crop_rank"
                             and choice["relative"][version]["eligible"] is True)
    # Trial names and shortlists may change. The measurement protocol must not.
    cfg = native["configuration"]
    policy = {name: cfg[name] for name in ("weight", "unit", "minimum_pairs",
                                          "maximum_regression", "significant_gain")}
    policy.update({name: choice["settings"][name] for name in
                   ("minimum_common", "sensor_weight", "equivalence", "minimum_image_edge")})
    for key, base, report, image in (("sensor", NATIVE, native, "matched.png"),
                                     ("full_resolution", PLATE, choice, "full.png")):
        filename = f"{key}-stability.json"
        tests = take(f"{base}/transforms/stability.json", filename)
        spec = tests["spec"]
        if (report["evidence"]["stability"] != hashes[filename]
                or spec["photo"] != identity[0]
                or spec["inputs"][version] != hashes[image]
                or report["evidence"]["images"][version] != hashes[image]):
            raise ValueError("照片、复测或渲染摘要不一致")
        spec = {k: spec[k] for k in ("settings", "weights")}
        if policy.setdefault("probes", spec) != spec:
            raise ValueError("两档复测的参数不一致")
        row = choice[key][version]
        samples = tests["runs"][version]["observed"]
        probes = {str(p["index"]): [p["sface"], p["landmarks"]] for p in samples}
        if len(probes) != len(samples) or len(probes) != row["pairs"]:
            raise ValueError("重复或缺失的测量编号")
        observed[key] = {"row": row, "probes": probes}
    observed["policy"] = policy
    return observed


def compare(best, trial):
    if trial["photos"] != best["photos"]:
        raise ValueError("无法跨输入照片比较")
    if trial["judges"] != best["judges"]:
        raise ValueError("评测程序或配置发生改变，请另建实验基线")
    if trial["local_rejected"]:
        return {"reason": "local_rejection"}
    cfg = best["policy"]
    if cfg != trial["policy"]:
        raise ValueError("目标、权重或裁切方案已改变，不能并入同一组实验")
    scales = ("sensor", "full_resolution")
    common = set.intersection(*(set(h[k]["probes"]) for h in (best, trial) for k in scales))
    if len(common) < max(cfg["minimum_common"], cfg["minimum_pairs"]):
        raise ValueError("共同裁切样本不足")

    # Cross-run extension of pipeline/scripts/cross_scale.py::losses.
    # Positive gain means the candidate has LOWER loss than the incumbent.
    def cost(row, key):
        value = row[key]
        if not math.isfinite(value):
            raise ValueError("检测到无效数值")
        return 1 - value if key in ("identity", "shared") else value

    def loss(record, ix):
        identity, landmark = record["probes"][ix]
        item = dict(record["row"], identity=identity, landmark=landmark)
        return sum(cost(item, k) * weight / cfg["unit"][k] for k, weight in cfg["weight"].items())

    gains, blocked = {}, []
    for key in scales:
        base, candidate = best[key], trial[key]
        for metric, limit in cfg["maximum_regression"].items():
            if cost(candidate["row"], metric) - cost(base["row"], metric) > limit:
                blocked.append(f"{key}.{metric}")
        gains[key] = median(loss(base, i) - loss(candidate, i) for i in common)
    w = cfg["sensor_weight"]
    gain = w * gains["sensor"] + (1 - w) * gains["full_resolution"]
    if blocked or not trial["eligible"]:
        reason = "regression"
    elif gain <= cfg["equivalence"]:
        reason = "equivalent" if abs(gain) <= cfg["equivalence"] else "worse"
    elif gain < cfg["significant_gain"]:
        reason = "small_gain"
    else:
        reason = "improved"
    return {"reason": reason, "gain": gain, "pairs": len(common),
            "by_scale": gains, "blocked": blocked}


def plan(requested, folder):
    """Freeze the work order once. Regional colour errors only order the work."""
    if requested:
        names = [requested] if isinstance(requested, str) else list(requested)
        if len({" ".join(s.split()).casefold() for s in names}) != len(names):
            raise ValueError("优化方向重复，请将同一方向合并")
        return names
    areas = load(folder / "metrics.json").get("regions", {})
    if not (folder / "features.json").exists() or not load(folder / "features.json").get("glasses"):
        areas.pop("glasses", None)
    if not (folder / "groom.json").exists() or not load(folder / "groom.json").get("beard"):
        areas.pop("beard", None)
    measured = []
    for key, label in REGIONS.items():
        region = areas.get(key) or {}
        error = region.get("delta_e76")
        if error is not None and math.isfinite(error) and error > 0 and region.get("pixels", 1) > 0:
            measured.append((label, error))
    measured.sort(key=lambda pair: pair[1], reverse=True)
    return ["脸型与五官比例", *(label for label, _ in measured)]


def directions(baseline):
    # Older notebooks stored one focus and a numeric budget in every row.
    return baseline.get("directions", [baseline["focus"]])


def next_focus(baseline, last):
    if last["stop"]:
        return None
    if last["stalled"] < PATIENCE:
        return last["focus"]
    names = directions(baseline)
    return names[names.index(last["focus"]) + 1]


def advance(baseline, last, index, improved):
    focus = next_focus(baseline, last)
    if focus is None:
        raise ValueError(f"本组试验已经停止 {last['stop']}")
    stalled = 0 if improved else 1 + (last["stalled"] if last["focus"] == focus else 0)
    winner = index if improved else last["winner"]
    stop = None
    if stalled >= PATIENCE and focus == directions(baseline)[-1]:
        stop = "plateau"
    elif baseline["budget"] is not None and index >= baseline["budget"]:
        stop = "round_budget"
    return focus, winner, stalled, stop


def history(store):
    entries = sorted(p for p in store.iterdir() if re.fullmatch(r"\d{6}", p.name))
    if not entries:
        raise ValueError("没有 RSI 基线")
    records = []
    for i, folder in enumerate(entries):
        record = load(folder / "record.json")
        if int(folder.name) != i or record["index"] != i:
            raise ValueError("历史轮次不连续")
        if i:
            expected = advance(records[0], records[-1], i, record["decision"]["reason"] == "improved")
            if expected != tuple(record[k] for k in ("focus", "winner", "stalled", "stop")):
                raise ValueError("历史方向、最优轮次或停止记录不一致")
        records.append(record)
    return records


def summary(store, records):
    baseline = records[0]
    last = records[-1]
    win = records[last["winner"]]
    pending = next_focus(baseline, last)
    focus = pending or last["focus"]
    stats = {name: dict(focus=name, rounds=0, improvements=0, stalled=0, state="pending")
             for name in directions(baseline)}
    for row in records[1:]:
        item = stats[row["focus"]]
        item["rounds"] += 1
        item["improvements"] += int(row["decision"]["reason"] == "improved")
        item["stalled"] = row["stalled"]
        if row["stalled"] >= PATIENCE:
            item["state"] = "plateau"
    if stats[focus]["state"] != "plateau":
        stats[focus]["state"] = last["stop"] or "active"
    return {"study": str(store), "focus": focus, "next_focus": pending, "rounds": last["index"],
            "directions": list(stats.values()), "patience": PATIENCE, "best_round": win["index"],
            "budget": baseline["budget"], "stalled": stats[focus]["stalled"], "stop": last["stop"],
            "best": win["measurement"]["version"], "best_folder": str(store / f"{win['index']:06d}"),
            "history": [{"round": row["index"], "focus": row["focus"], "stalled": row["stalled"],
                         "version": row["measurement"]["version"],
                         "hypothesis": row["hypothesis"], **row["decision"]} for row in records]}


def save_trial(args, store, records):
    i = len(records)
    if i and records[-1]["stop"]:
        raise ValueError(f"本组试验已经停止 {records[-1]['stop']}")
    if i and getattr(args, "focus", None) and args.focus != next_focus(records[0], records[-1]):
        raise ValueError("本轮方向与当前计划不一致，请先运行 rsi status")
    with TemporaryDirectory(dir=store, prefix=".record-") as scratch:
        work = Path(scratch)
        trial = snapshot(args.root, work, args.version)
        if not i:
            if not trial.get("eligible"):
                raise ValueError("基线须已通过原流水线两档复测和局部检查")
            decision, winner, stalled = {"reason": "baseline"}, 0, 0
            compare(trial, trial)  # Verify common probe coverage before freezing a baseline.
            names = plan(args.focus, work)
            budget, focus, note, stop = args.budget, names[0], None, None
        else:
            budget, note = records[0]["budget"], args.hypothesis
            if any(trial["hashes"]["matched.png"] == r["measurement"]["hashes"]["matched.png"]
                   for r in records):
                raise ValueError("此渲染已记录，不能重复计算轮次")
            winner = records[-1]["winner"]
            base = records[winner]["measurement"]
            if source_digest(store / f"{winner:06d}" / "source") != base["source_sha256"]:
                raise ValueError("历史最优源码发生改变")
            for name, digest in base["hashes"].items():
                if sha(store / f"{winner:06d}" / name) != digest:
                    raise ValueError(f"历史最优证据发生改变 {name}")
            decision = compare(base, trial)
            if args.veto:
                decision.update(reason="visual_veto", veto=args.veto)
            focus, winner, stalled, stop = advance(records[0], records[-1], i,
                                                   decision["reason"] == "improved")
        record = {"index": i, "focus": focus, "budget": budget,
                  "time": datetime.now(timezone.utc).isoformat(), "hypothesis": note,
                  "measurement": trial, "decision": decision, "winner": winner,
                  "stalled": stalled, "stop": stop}
        if not i:
            record["directions"] = names
        write(work / "record.json", record)
        work.rename(store / f"{i:06d}")
    return record


def execute(args):
    store = args.study.resolve()
    if args.op == "status":
        return summary(store, history(store))
    if args.op == "start":
        if args.study.is_symlink() or store.exists():
            raise ValueError("实验目录已存在，请用 rsi status 查看")
        root = args.root.resolve()
        if store.is_relative_to(ENGINE) or any(store.is_relative_to(root / name)
                for name in ("assets", "scripts", "configs", "tests", "licenses", "checkpoints")):
            raise ValueError("请在源码、照片和检查点目录之外创建实验")
        store.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=store.parent, prefix=".baseline-") as tmp:
            staging = Path(tmp)
            (staging / ".gitignore").write_text("*\n")
            initial = save_trial(args, staging, [])
            staging.rename(store)
        return summary(store, [initial])
    with (store / "000000/record.json").open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rows = history(store)
        rows.append(save_trial(args, store, rows))
        return summary(store, rows)
