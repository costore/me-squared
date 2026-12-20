"""Physical model comparison, unchanged coordinates, pigment, camera and light."""
import bpy,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import scene,fibre_optics
from scripts.common import read,write,digest


def execute(folder):
    path=folder/'request.json'
    info=read(path)
    if digest(bpy.data.filepath)!=info['sha']:
        raise ValueError('Portrait file changed')
    device=scene.device()
    s=bpy.context.scene
    s.cycles.samples=info['samples']
    s.cycles.seed=info['seed']
    s.cycles.use_adaptive_sampling=False
    s.render.use_persistent_data=True
    s.render.use_border=True
    s.render.use_crop_to_border=False
    s.render.image_settings.color_depth='16'
    a,b,c,d=info['box']
    w,h=info['wh']
    s.render.resolution_percentage=info['percent']
    s.render.border_min_x=max(0.,(a-14)/w)
    s.render.border_max_x=min(1.,(c+14)/w)
    s.render.border_min_y=max(0.,1.-(d+14)/h)
    s.render.border_max_y=min(1.,1.-(b-14)/h)
    rows=[]
    for i,row in enumerate(info['exposures']):
        target=folder/('%02d.png'%i)
        key={'index':i,'request':digest(path)}
        record=target.with_suffix('.json')
        if not (target.exists() and record.exists() and read(record)==dict(**key,sha=digest(target))):
            shape,settings=fibre_optics.derive(row)
            old=s.cycles_curves.shape
            previous=[(t,t.default_value) for t,_ in settings]
            s.cycles_curves.shape=shape
            for socket,value in settings:
                socket.default_value=value
            bpy.context.view_layer.update()
            tmp=target.with_suffix('.partial.png')
            scene.render(tmp)
            tmp.replace(target)
            for socket,value in previous:
                socket.default_value=value
            s.cycles_curves.shape=old
            write(record,dict(**key,sha=digest(target)))
        rows.append(read(record))
        print('Shaft study',i,row['shape'],flush=True)
    write(folder/'status.json',dict(rows=rows,device=device,request=digest(path)))


if __name__=='__main__':
    execute(Path(sys.argv[sys.argv.index('--')+1]))
