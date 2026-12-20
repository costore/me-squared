"""Keep each subject's inputs, code, annotations, caches and renders together."""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

PACKAGE = Path(__file__).resolve().parents[1]
ENGINE = PACKAGE / "pipeline"
FORMATS = {".jpg", ".jpeg", ".jfif", ".png", ".heic", ".heif", ".webp",
           ".tif", ".tiff", ".avif", ".bmp"}
MARKER = ".me-squared/input.json"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
                    + "\n", encoding="utf-8")


def photo_files(source):
    if source.is_symlink():
        raise ValueError(f"照片路径不能是符号链接 {source}")
    if (source / "run_pipeline.sh").is_file() or (source / "checkpoints/stages.json").is_file():
        raise ValueError("请指定照片文件或专用输入目录，不要传入整个工程")
    files = [source] if source.is_file() else sorted(source.rglob("*"))
    photos = [p for p in files if p.suffix.lower() in FORMATS
              and p.is_file() and not p.is_symlink()]
    if not photos:
        raise ValueError(f"找不到支持的源照片 {source}")
    return photos


def inventory(root):
    folder = root / "assets"
    return {str(p.relative_to(root)): sha(p) for p in photo_files(folder)}


def copy_source(src, dest):
    # A run can also contain hundreds of GB of private/generated data.
    # Copy the source allowlist, never a recursive copy of a whole run.
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("scripts", "tests", "configs", "licenses"):
        if (src / name).is_symlink():
            raise ValueError(f"源码目录不能是符号链接 {src / name}")
        for path in (src / name).rglob("*"):
            rel = path.relative_to(src)
            if not path.is_file() or path.is_symlink() or any(
                s in {"__pycache__", "annotations", "optical-targets", ".pytest_cache"}
                for s in rel.parts
            ):
                continue
            if name != "licenses" and path.suffix not in {".py", ".sh", ".html", ".json", ".cjs"}:
                continue
            target = dest / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    for name in ("LICENSES.md", "pytest.ini", "run_pipeline.sh", "prompt.txt",
                 "requirement.txt", *(p.name for p in src.glob("requirements*")
                                      if p.suffix in {".in", ".txt", ".lock"})):
        path = src / name
        if path.is_file() and not path.is_symlink():
            shutil.copy2(path, dest / name)


def source_digest(root):
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if path.is_file():
            digest.update(str(path.relative_to(root)).encode() + b"\0")
            digest.update(sha(path).encode())
    return digest.hexdigest()


def share_tools(root, base):
    # Only a prepared local installation may be shared. Never share its assets,
    # annotations, identity-specific checkpoints, entire .cache or run outputs.
    for name in (".venv/bin/python", ".tools/blender", "models/face_landmarker.task",
                 ".cache/ict.zip"):
        if not (base / name).is_file():
            raise ValueError(f"复用目录缺少 {base / name}")
    for source, marker in (("requirements.lock", ".portrait-lock"),
                           ("requirements-iris.txt", ".portrait-iris-lock")):
        if sha(root / source) != sha(base / ".venv" / marker):
            raise ValueError(f"依赖锁不一致，不能复用 {base / '.venv'}")
    for name in (".venv", ".tools", "models", ".cache/ict.zip", ".cache/pore.zip"):
        if (base / name).exists():
            target = root / name
            target.parent.mkdir(exist_ok=True)
            target.symlink_to((base / name).resolve(), target_is_directory=(base / name).is_dir())


def init_run(target, source, reuse=None, from_round=None):
    if target.exists() or target.is_symlink():
        raise ValueError(f"请使用新目录，已有目录可直接续跑 {target}")
    target = target.resolve()
    photos = photo_files(source)
    if source.is_dir() and target.is_relative_to(source.resolve()):
        raise ValueError("运行目录不能在输入目录中")
    if target.is_relative_to(ENGINE) or (from_round and target.is_relative_to(from_round.resolve())):
        raise ValueError("运行目录不能在源码模板中")
    if reuse and any(target.is_relative_to((reuse / name).resolve())
                     for name in ("assets", ".venv", ".tools", "models", "checkpoints", ".cache")):
        raise ValueError("运行目录不能放进复用工程的数据和依赖目录")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent, prefix=".me-init-") as tmp:
        wd = Path(tmp)
        copy_source(from_round / "source" if from_round else ENGINE, wd)
        if from_round:
            digest = load(from_round / "record.json")["measurement"]["source_sha256"]
            if source_digest(wd) != digest:
                raise ValueError("归档源码不完整或已改变")
        (wd / ".gitignore").write_text("*\n")
        for photo in photos:
            rel = photo.name if source.is_file() else photo.relative_to(source)
            output = wd / "assets" / rel
            output.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(photo, output)
        if reuse:
            share_tools(wd, reuse.resolve())
        (wd / MARKER).parent.mkdir()
        write(wd / MARKER, {"format": 1, "photos": inventory(wd),
                            "from_round": str(from_round.resolve()) if from_round else None,
                            "reuse": str(reuse.resolve()) if reuse else None})
        wd.rename(target)
    return {"workspace": str(target), "photos": len(photos)}


def launch(root, args):
    root = root.resolve()
    if not (root / MARKER).is_file():
        raise ValueError("仅运行 me init 创建的工作区。旧工程可用 status 读取，原入口保持可用")
    meta = load(root / MARKER)
    if inventory(root) != meta["photos"]:
        raise ValueError("照片集合或内容已改变，请为新输入另建工作区")
    command = ["bash", "run_pipeline.sh"]
    if args.list:
        command.append("--list")
    if args.to:
        command.extend(["--to", args.to])
    env = os.environ.copy()
    env["PORTRAIT_RUN_DIR"] = str(root)
    env.pop("PYTHONPATH", None)
    if args.cpu:
        env["PORTRAIT_DEVICE"] = "CPU"
    if args.offline or meta["reuse"]:
        command.append("--offline")
    if meta["reuse"]:
        # A modified lockfile would make the shell bootstrap update another run.
        for lock, tag in (("requirements.lock", ".portrait-lock"),
                          ("requirements-iris.txt", ".portrait-iris-lock")):
            if sha(root / lock) != sha(root / ".venv" / tag):
                raise ValueError("依赖锁已改变，请使用独立环境")
    return subprocess.run(command, cwd=root, env=env).returncode


def iteration_counts(root, rows, good):
    """Counts overlap. The initial search belongs to the same-view catalog."""
    counts = {}
    if "feedback" in good:
        counts["initial_feedback"] = rows["feedback"].get("summary", {}).get("renders")
    if "studio" in good:
        counts["studio"] = rows["studio"].get("summary", {}).get("trials")
    if "report" in good:
        report = rows["report"]
        totals = report.get("summary", {})
        counts["same_view"] = totals.get("versions")
        counts["studio"] = totals.get("studio", counts.get("studio"))
        name = "reports/iterations.csv"
        receipt = report.get("products", {}).get(name)
        if receipt:
            path = root / name
            if not path.is_file() or sha(path) != receipt["sha256"]:
                raise ValueError("迭代清单缺失或与报告摘要不一致")
            with path.open(encoding="utf-8-sig", newline="") as stream:
                catalog = list(csv.DictReader(stream))
            if len(catalog) != counts["same_view"] or any(
                    row[k] not in ("True", "False") for row in catalog for k in ("accepted", "selected")):
                raise ValueError("迭代清单与报告轮数或格式不一致")
            counts["accepted"] = sum(row["accepted"] == "True" for row in catalog)
            counts["rejected"] = len(catalog) - counts["accepted"]
            counts["lineage"] = sum(row["selected"] == "True" for row in catalog)
    return {k: v for k, v in counts.items() if v is not None}


def status(root):
    """A read-only query, also supported on legacy data with no .venv."""
    root = root.resolve()
    journal = root / "checkpoints/stages.json"
    if not journal.exists() and not (root / MARKER).exists():
        raise ValueError(f"未找到项目记录 {root}")
    rows = load(journal) if journal.exists() else {}
    good = []
    pending = None
    for name, row in rows.items():
        if row.get("status") != "complete":
            pending = name
            break
        good.append(name)
    choice = next(((name, rows[name]["summary"]["selected"]) for name in reversed(good)
                   if name in ("cross_scale", "capture_review", "report") and
                   rows[name].get("summary", {}).get("selected")), None)
    if not choice:
        choice = next(((name, rows[name]["summary"]["selected"]) for name in reversed(good)
                       if isinstance(rows[name].get("summary", {}).get("selected"), str)
                       and (root / "checkpoints/feedback" / rows[name]["summary"]["selected"]
                            / "metrics.json").is_file()), (None, None))
    stage, version = choice
    result = {"workspace": str(root), "completed": len(good),
              "last_completed": good[-1] if good else None, "pending": pending,
              "selection_stage": stage, "selected": version, "delivered": None,
              "artifacts": []}
    counts = iteration_counts(root, rows, good)
    if counts:
        result["iterations"] = counts
    if "cross_scale" in good:
        path = "checkpoints/feedback/cross_scale.json"
        entry = rows["cross_scale"]["products"][path]
        if sha(root / path) != entry["sha256"]:
            raise ValueError("跨分辨率选择记录与已登记内容不一致")
        record = load(root / path)
        if record["best"] != version or record["best"] != rows["cross_scale"]["summary"]["selected"]:
            raise ValueError("跨分辨率选择结果与阶段记录不一致")
        result.update(equivalent=record["equivalent"], native=record["sensor"][version],
                      full_resolution=record["full_resolution"][version])
    edit = root / "outputs/edit.json"
    if "assembly" in good and edit.is_file():
        registered = rows["assembly"]["products"]
        if sha(edit) != registered["outputs/edit.json"]["sha256"]:
            raise ValueError("装配记录与已登记内容不一致")
        release = load(edit)
        model = root / "outputs/digital_human.blend"
        receipt = registered["outputs/digital_human.blend"]
        if (release["file"] != model.name or release["sha"] != receipt["sha256"]
                or not model.is_file() or model.stat().st_size != receipt["bytes"]):
            raise ValueError("装配版模型缺失或与装配记录不一致")
        result["delivered"] = release["version"]
    for name, path in (("assembly", "outputs/digital_human.blend"),
                       ("assembly", "outputs/digital_human_sculpt.blend"),
                       ("assembly", "textures/final/manifest.json"),
                       ("glb", "outputs/digital_human.glb"),
                       ("turntable", "outputs/videos/turntable.mp4"),
                       ("report", "outputs/comparison.png"), ("report", "reports/index.html"),
                       ("report", "reports/quality.md"), ("report", "reports/iterations.csv")):
        if name in good and (root / path).is_file():
            result["artifacts"].append(path)
    return result
