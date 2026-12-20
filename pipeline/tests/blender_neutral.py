"""Real Blender integration tests at the selected photo, intermediate and estimated neutral endpoints."""
import sys
from pathlib import Path
import bpy
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import probe_neutral as n
from scripts.common import read,write,digest


def test_file(where):
    obj=bpy.data.objects[n.MAIN]
    key=obj.data.shape_keys.key_blocks['Photo expression']
    start=key.value
    study=read(where/'basis.json')
    assert study['version']==bpy.context.scene['version']
    neutral=Path(bpy.data.filepath).name=='digital_human_neutral.blend'
    assert start==(0. if neutral else 1.)
    code='neutral' if neutral else 'export'
    assert digest(bpy.data.filepath)==study[code]
    assert len(study['controls'])>=9
    rows=[]
    for value in n.OPT['blend_checks']:
        key.value=value
        bpy.context.view_layer.update()
        rec=n.inspect(value,study)
        print('NEUTRAL TEST',value,rec,flush=True)
        assert n.nf.wet_safe(rec['tissue'],n.OPT['tissue_ratio'])
        assert rec['contact']['globe_intersections']==0
        assert rec['contact']['incorrect_exits']==0
        assert rec['contact']['wet_contact_mm']<=n.OPT['lash_limit_mm']
        assert rec['crossings']==rec['flips']==0
        assert rec['motion_peak_error_mm']<n.OPT['point_tolerance_mm']
        rows.append(rec)
    key.value=start
    assert rows[-1]['motion_mm']>.2 and rows[0]['motion_mm']<.00016
    assert study['pose_max_error_mm']<.00016
    assert study['basis_error_after_mm']<.00016
    proof='reopen-neutral.json' if neutral else 'reopen.json'
    write(where/proof,dict(sha=study[code],basis=digest(where/'basis.json'),frames=rows))
    print('NEUTRAL_OK',len(rows),len(study['controls']))


if __name__=='__main__':
    test_file(Path(sys.argv[sys.argv.index('--')+1]))
