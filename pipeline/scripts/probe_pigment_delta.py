"""Registered skin-pigment exposures and native application with unchanged geometry."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
from scripts import revision,scene
from scripts.common import CP,read,write,digest
from scripts.labial_light import install


def controller(spec):
    glasses=bpy.data.collections[spec['optics']]
    hair=next(o for o in bpy.context.scene.objects if o.type=='CURVES' and o.get('region')=='brows')
    if glasses.hide_render or hair.hide_render:
        raise ValueError('Missing fitted optics or brow geometry')
    def edit(trial):
        glasses.hide_render=trial['bare']
        hair.hide_render=trial['hide_brows']
        f=CP/trial['folder']
        if trial['index']:
            install(f,trial)
        bpy.context.view_layer.update()
        return dict(bare=bool(glasses.hide_render),hide_brows=bool(hair.hide_render),
                    settings=trial['params'],channels=trial.get('channels',{}))
    return edit


def prepare(dst,operation):
    src=Path(bpy.data.filepath).resolve().parent
    req=revision.request(src,dst)
    cfg=read(dst/'params.json')
    s=bpy.context.scene
    if (s['version']!=src.name or cfg['inherited'][-1]!=read(src/'params.json')['native']
          or s.camera.name!='Camera • reference'):
        raise ValueError('Parent camera or material changed')
    data=cfg['native'][operation]
    install(dst,data)
    bpy.context.preferences.filepaths.save_version=0
    s['version']=dst.name
    s['parent_capture']=src.name
    s.cycles.samples=int(cfg['quality'])
    s.render.filepath='//matched.png'
    bpy.context.view_layer.update()
    scene.save(dst/'portrait.blend')
    write(dst/'prepared.json',dict(input=req,sha=digest(dst/'portrait.blend'),
                 operations=[operation],statistics=data))


if __name__=='__main__':
    from scripts import probe_relay
    op,where=sys.argv[sys.argv.index('--')+1:]
    if op!='study':
        raise ValueError('Expected paired material controls')
    lab=Path(where).resolve()
    plan=read(lab/'plan.json')
    if 'native' in plan:
        from scripts.pigment_delta import resized
        r=bpy.context.scene.render
        original=[r.resolution_x,r.resolution_y]
        if (original!=plan['native'] or
              resized(plan['native_box'],original,plan['resolution'])!=plan['box']):
            raise ValueError('Proof lost the original frame')
        r.resolution_x,r.resolution_y=plan['resolution']
    probe_relay.study(lab,controller)
