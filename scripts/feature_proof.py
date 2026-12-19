"""Save and inspect optical aperture and frame placement before groom generation."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from scripts.common import CP,read
from scripts import scene
from scripts.build_mouth import mouth
from scripts.build_glasses import glasses
from scripts.build_eyes import eyes
from scripts.build_skin_material import make_head,skin

folder=CP/'06_features'
s=scene.reset()
scene.device()
scene.quality(24,.018)
make_head(skin())
scene.ref_light()
scene.camera_from_fit(read(CP/'03_relief/fit.json')['cameras'][0])
v=np.load(CP/'03_relief/geometry.npz')['posed'][0]
eyes(v)
mouth(v)
col=glasses()
scene.save(folder/'optics.blend')
scene.render(folder/'optics.png')
if len(col.objects):
    col.hide_render=True
    scene.render(folder/'uncovered.png')
