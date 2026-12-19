"""Shared files, units and versioned inputs. Also safe inside Blender's Python."""
from pathlib import Path
import json
import hashlib
import os

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.getenv('PORTRAIT_RUN_DIR', ROOT)).expanduser().resolve()
if DATA.is_relative_to((ROOT/'assets').resolve()):
    raise ValueError('Output folder cannot be inside the source photos directory')
CACHE, MODELS = ROOT / '.cache', ROOT / 'models'
CP, OUT, REPORT, TEX = [DATA/d for d in ('checkpoints', 'outputs', 'reports', 'textures')]
for directory in (CACHE, MODELS, CP, OUT, REPORT, TEX, OUT/'renders', OUT/'videos'):
    directory.mkdir(parents=True, exist_ok=True)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _plain(v):
    if isinstance(v, Path):
        return str(v)
    return v.tolist()


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False,
                              default=_plain) + "\n", encoding="utf-8")
    tmp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()


CONFIG = read(ROOT / 'configs/pipeline.json')
BLENDER = os.environ.get("PORTRAIT_BLENDER", str(ROOT / '.tools/blender'))
