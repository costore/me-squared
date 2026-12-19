"""Re-render actual material variants, including interplay with the ocular transmission paths."""
from pathlib import Path
import sys,bpy
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.common import read,write,digest
from scripts import scene


def run(dst):
    doc=dst/'plan.json'
    request=read(doc)
    if request['scene']!=digest(bpy.data.filepath):
        raise ValueError('Not the measured lid')
    s=bpy.context.scene
    dev=scene.device()
    s.cycles.seed=request['seed']
    s.cycles.samples=request['samples']
    s.cycles.use_adaptive_sampling=False
    s.render.use_persistent_data=True
    s.render.use_border=True
    s.render.use_crop_to_border=False
    s.render.image_settings.color_depth='16'
    x,y,b,d=request['box']
    w,h=request['size']
    s.render.border_min_x=x/w
    s.render.border_max_x=b/w
    s.render.border_min_y=1.-d/h
    s.render.border_max_y=1.-y/h
    nodes=bpy.data.materials['Dermis • physical skin'].node_tree.nodes
    out=[]
    for i,item in enumerate(request['steps']):
        target=dst/f'{i:02d}.png'
        stamp=target.with_suffix('.json')
        if not target.is_file():
            for key,sig in item['files'].items():
                source=dst/f'{i:02d}'/(key+'.png')
                if digest(source)!=sig:
                    raise ValueError('Changed map')
                img=bpy.data.images.load(str(source),check_existing=False)
                img.colorspace_settings.name='sRGB' if key=='albedo' else 'Non-Color'
                nodes['base_color' if key=='albedo' else key].image=img
            bpy.context.view_layer.update()
            tmp=target.with_suffix('.partial.png')
            scene.render(tmp)
            write(stamp,dict(scene=request['scene'],plan=digest(doc),index=i,device=dev,sha=digest(tmp)))
            tmp.replace(target)
        row=read(stamp)
        if (row['plan']!=digest(doc) or row['sha']!=digest(target) or row['index']!=i):
            raise ValueError('Bad eyelid test')
        out.append(row)
        print('Tarsal plate',i,dev,flush=True)
    write(dst/'captured.json',out)


if __name__=='__main__':
    run(Path(sys.argv[sys.argv.index('--')+1]))
