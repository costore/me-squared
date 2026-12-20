"""Ablate each surface component on the same forehead crop at the same exposure."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
from scripts import scene
from scripts.common import ROOT,digest,read,write
from scripts.build_skin_material import MAIN


def run(folder):
    opt=read(ROOT/'configs/microrelief.json')['bracket']
    folder.mkdir(exist_ok=True,parents=True)
    tag=dict(source=digest(bpy.data.filepath),settings=opt)
    info=folder/'source.json'
    if info.exists() and read(info)!=tag:
        raise ValueError('Input scene or bracket changed')
    write(info,tag)
    s=bpy.context.scene
    device=scene.device()
    s.cycles.samples=opt['samples']
    s.cycles.use_adaptive_sampling=False
    s.cycles.use_denoising=True
    s.render.resolution_percentage=opt['percentage']
    s.render.image_settings.file_format='PNG'
    s.render.image_settings.color_depth='16'
    s.render.use_persistent_data=True
    w,h=s.render.resolution_x,s.render.resolution_y
    left,top,right,bottom=opt['crop']
    s.render.use_border=True
    s.render.use_crop_to_border=True
    s.render.border_min_x=left/1280
    s.render.border_max_x=right/1280
    s.render.border_min_y=1.-bottom/1707
    s.render.border_max_y=1.-top/1707
    tree=bpy.data.objects[MAIN].data.materials[0].node_tree
    n=tree.nodes
    inputs={'normal':n['Tangent relief'].inputs['Strength'],
        'micro':n['Detail + pores'].inputs[0],
        'pores':n['Pore strength'].inputs[1],
        'elevation':n['Signed surface height'].inputs['Scale'],
        'shine':n['specular gain'].inputs[1],
        'film':n['Skin'].inputs['Coat Weight'],
        'pigment':n['Skin'].inputs['Base Color']}
    def store(s):
        return (s.links[0].from_socket if s.is_linked else None,
                s.default_value if s.type=='VALUE' else s.default_value[:])
    former={k:store(v) for k,v in inputs.items()}
    passes=dict(control=[],pores=['pores'],micro=['micro'],normal=['normal'],elevation=['elevation'],
           shine=['film','shine'],pigment=['pigment'],bare=['normal','elevation','pores','film','shine'])
    for key,off in passes.items():
        path=folder/(key+'.png')
        meta=path.with_suffix('.json')
        if meta.exists() and path.exists() and read(meta)['sha256']==digest(path):
            continue
        for mode,value in inputs.items():
            for link in list(value.links):
                tree.links.remove(link)
            source,prior=former[mode]
            if mode in off:
                value.default_value=0. if value.type=='VALUE' else (.36,.192,.110,1.)
            elif source is not None:
                tree.links.new(source,value)
            else:
                value.default_value=prior
        scene.render(path)
        write(meta,dict(removed=off,device=device,sha256=digest(path)))
    write(folder/'complete.json',dict(order=list(passes),source=tag))


if __name__=='__main__':
    run(Path(sys.argv[sys.argv.index('--')+1]))
