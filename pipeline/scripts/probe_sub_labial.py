"""Paired Cycles tests of UV pigment and physical Curves below the lip."""
from pathlib import Path
import sys
import bpy
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import probe_relay
from scripts.probe_facial_fibres import reader
from scripts.labial_light import install
from scripts.common import CP,read,digest


def controller(spec):
    hair=reader('beard')
    def edit(trial):
        guide=hair(trial['groom'])
        install(CP/trial['folder'],trial)
        bpy.context.view_layer.update()
        return dict(settings=trial['params'],hair=guide,pigment=trial['channels']['albedo']['sha'])
    return edit


def controls(lab):
    from scripts.pigment_delta import resized
    spec=read(lab/'plan.json')
    r=bpy.context.scene.render
    wh=[r.resolution_x,r.resolution_y]
    if (wh!=spec['original'] or spec['box']!=resized(spec['rect'],wh,spec['resolution']) or
        digest(bpy.data.filepath)!=spec['model']):
        raise ValueError('The local treatment belongs to a different scene')
    r.resolution_x,r.resolution_y=spec['resolution']
    probe_relay.study(lab,controller)


if __name__=='__main__':
    op,path=sys.argv[sys.argv.index('--')+1:]
    if op!='controls':
        raise ValueError('Unknown pigment test')
    controls(Path(path).resolve())
