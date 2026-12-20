"""Transient, localized component comparisons on a saved Cycles portrait."""
import sys
from pathlib import Path
from contextlib import contextmanager
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
from scripts.build_skin_material import MAIN
from scripts import scene
from scripts.common import write,read,REPORT,CP


@contextmanager
def isolate(m,mode):
    attrs={'no_gloss':'visible_glossy','no_shadow':'visible_shadow','no_lens':'hide_render'}
    if mode not in attrs and mode not in ['all','bare','diffuse','flat','gray','flat_spec','highlight']:
        raise ValueError(mode)
    table=m.node_tree
    undo=[]
    def unlink(input,value=None):
        if input.is_linked:
            src=input.links[0].from_socket
            table.links.remove(input.links[0])
            undo.append(lambda:table.links.new(src,input))
        if value is not None:
            last=input.default_value
            if hasattr(last,'__len__'):
                last=tuple(last)
            undo.append(lambda:setattr(input,'default_value',last))
            input.default_value=value
    glass=bpy.data.collections['05 • Spectacles']
    state=glass.hide_render
    try:
        glass.hide_render=mode!='all' and mode not in attrs
        if mode in attrs:
            key=attrs[mode]
            for ob in glass.objects:
                value=getattr(ob,key)
                undo.append(lambda ob=ob,key=key,value=value:setattr(ob,key,value))
                setattr(ob,key,mode=='no_lens' and ob.name.startswith('Lens'))
        skin=table.nodes['Skin'].inputs
        if mode in ('flat','gray','flat_spec'):
            unlink(skin['Normal'])
            unlink(table.nodes['Output'].inputs['Displacement'])
        if mode in ('flat','gray','diffuse'):
            unlink(skin['Specular IOR Level'],0.)
            unlink(skin['Subsurface Weight'],0.)
        if mode in ('gray','highlight'):
            unlink(skin['Base Color'],(.345,.2,.12,1.))
        yield
    finally:
        glass.hide_render=state
        for fn in reversed(undo):
            fn()


def capture(dest,rect,modes):
    s=bpy.context.scene
    scene.device()
    s.cycles.samples=42
    s.cycles.adaptive_threshold=.009
    s.render.image_settings.color_depth='16'
    s.render.use_persistent_data=True
    s.render.use_border=True
    s.render.use_crop_to_border=True
    w,h=s.render.resolution_x,s.render.resolution_y
    x,y,x1,y1=rect
    s.render.border_min_x=x/w
    s.render.border_min_y=1.-y1/h
    s.render.border_max_x=x1/w
    s.render.border_max_y=1.-y/h
    dest.mkdir(exist_ok=True,parents=True)
    m=bpy.data.objects[MAIN].data.materials[0]
    for mode in modes:
        with isolate(m,mode):
            bpy.context.view_layer.update()
            scene.render(dest/(mode+'.png'))
    write(dest/'sources.json',dict(modes=modes,region=rect,size=[w,h],version=s['version'],samples=s.cycles.samples,
            meaning=dict(all='Unmodified',bare='No spectacles',diffuse='No glasses, SSS or specular',
                         flat_spec='No glasses, normal or displacement',gray='Flat with uniform diffuse',
                         highlight='No glasses and uniform base colour',flat='Base colour and direct/indirect diffuse')))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('dest',type=Path)
    parser.add_argument('--rect',nargs=4,type=int,required=True)
    parser.add_argument('--modes',nargs='+',default=['all','bare','diffuse','highlight','flat_spec','flat','gray'])
    args=parser.parse_args(sys.argv[sys.argv.index('--')+1:])
    capture(args.dest,args.rect,args.modes)
