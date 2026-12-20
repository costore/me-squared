"""Measure local chin shading with the exact head, original camera and attached grooms."""
from pathlib import Path
import sys
import bpy
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.common import read,digest,write
from scripts.probe_head import run


def measure(lab):
    packet=lab/'plan.json'
    spec=read(packet)
    s=bpy.context.scene
    r=s.render
    if (s['version']!=spec['version'] or s.camera.name!='Camera • reference' or
            [r.resolution_x,r.resolution_y]!=spec['size'] or r.resolution_percentage!=100):
        raise ValueError('Chin probes require the original capture camera')
    r.use_border=True
    r.use_crop_to_border=False
    r.border_min_x,r.border_max_x,r.border_min_y,r.border_max_y=spec['border']
    s.cycles.seed=spec['seed']
    run(lab)
    v=read(lab/'verification.json')
    if not v['restored'] or v['groom']!=5:
        raise ValueError('Incomplete reset of the chin and attached hair')
    write(lab/'plate.json',dict(version=s['version'],lens=s.camera.data.lens,
          matrix=[list(row) for row in s.camera.matrix_world],seed=s.cycles.seed,
          measured=digest(lab/'verification.json'),plan=digest(packet)))


if __name__=='__main__':
    measure(Path(sys.argv[sys.argv.index('--')+1]))
