"""Blender pre-publication step. Only the live in-memory master is modified."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
from scripts.common import read,write,digest
from scripts.response_sync import PAIRED,protocol,declare


def synchronize(to,mode):
    src=Path(bpy.data.filepath).resolve()
    scene=bpy.context.scene
    if (src.parent.name!=scene['version'] or scene.camera.name!='Camera • reference'
            or mode not in ('edit','sculpt','both')):
        raise ValueError('Wrong Blender parent for display synchronization')
    view=scene.view_settings
    fit=read(src.parent/'params.json')['camera']
    live=dict(gamma=view.gamma,exposure=view.exposure,transform=view.view_transform,look=view.look)
    original={key:float(scene['capture_'+key]) for key in PAIRED}
    proof=declare(fit,live,original)
    proof.update(scripts=protocol(),version=src.parent.name,source=digest(src))
    for key in PAIRED:
        scene['capture_'+key]=live[key]
        scene['initial_capture_'+key]=original[key]
    scene['response_source']=proof['source']
    for item in ('edit','sculpt') if mode=='both' else (mode,):
        write(to/(item+'.response.json'),proof)
    print('Fitted shader output transform',live,'original capture attributes',original,flush=True)


if __name__=='__main__':
    destination,mode=sys.argv[sys.argv.index('--')+1:][:2]
    synchronize(Path(destination),mode)
