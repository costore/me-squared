"""Trace each portrait lamp plus direct and transmitted environment through a local crop."""
from pathlib import Path
import sys,bpy,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.common import read,write,digest,CP
from scripts.render import shot
from scripts import probe_layers


def study(dst):
    info=read(dst/'request.json')
    opt=info['settings']
    if digest(bpy.data.filepath)!=info['scene']:
        raise ValueError('Different studio')
    with shot(info['view'],opt['size'],opt['samples']) as s:
        if s['version']!=info['version']:
            raise ValueError('Unexpected face version')
        lights=[obj for obj in s.objects if obj.type=='LIGHT' and not obj.hide_render]
        roles={('Lamp%02d'%k):obj.name for k,obj in enumerate(lights)}
        roles.update(Ambient='WORLD',Fixed=None)
        r=s.render
        w,h=r.resolution_x,r.resolution_y
        cam=s.camera
        settings=dict(resolution=[w,h],lens_mm=cam.data.lens,eye=cam.name,
                position_m=list(cam.matrix_world.translation),camera_matrix=[list(row) for row in cam.matrix_world])
        with np.load(CP/'feedback'/info['version']/'optics.npz') as data:
            rims=data['rims'][:,:,[0,2,1]]*[1.,-1.,1.]
        local=(rims*.001-settings['position_m'])@np.asarray(settings['camera_matrix'])[:3,:3]
        sensor=local[:,:,:2]*[1.,-1.]*(h*cam.data.lens/36.)/-local[:,:,2:]+[.5*w-.5,.5*h-.5]
        x,y=sensor.reshape(-1,2).T
        margin=max(8,round(h*opt['padding']))
        box=[max(0,int(min(x))-margin),max(0,int(min(y))-margin),
             min(w,int(max(x))+margin),min(h,int(max(y))+margin)]
        r.use_border=True
        r.use_crop_to_border=False
        r.border_min_x,r.border_max_x,r.border_min_y,r.border_max_y=box[0]/w,box[2]/w,1.-box[3]/h,1.-box[1]/h
        write(dst/'spec.json',dict(source=info['scene'],settings=opt,sources=roles,
                      box=box,camera=settings,view=info['view']))
        probe_layers.capture(dst)


if __name__=='__main__':
    study(Path(sys.argv[sys.argv.index('--')+1]))
