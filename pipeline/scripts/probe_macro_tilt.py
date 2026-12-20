"""Establish the observed macro pivot, then measure native exposures."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
import numpy as np
from mathutils import Matrix
from scripts.macro_tilt import registered,OPT,write,digest,read
from scripts.render import shot
from scripts import scene
from scripts.plates import border


def run(folder):
    value=registered()
    spec=folder/'mapped.json'
    plan=dict(input=digest(bpy.data.filepath),parameters=OPT,result=value)
    if not spec.is_file():
        write(spec,plan)
    old=read(spec)
    if (old['input']!=plan['input'] or old['parameters']!=OPT or
          np.max(abs(np.asarray(old['result']['registered'])-value['registered']))>1.e-7 or
          old['result']['offset']!=value['offset']):
        raise ValueError('Changed camera, model or focus pivot')
    for key in ('incumbent','candidate'):
        r=value[key]
        print(key,r['offset'],r['fraction_3px'],r['median_px'],r['p85_px'],r['inside'])
    print('Orientation',value['orientation'],value['qualified'],flush=True)
    if len(sys.argv)<=sys.argv.index('--')+2 or not value['qualified']:
        return
    batch=sys.argv[sys.argv.index('--')+2]
    render(folder,old['result'],batch)


def render(folder,result,batch):
    preview=batch=='preview'
    size=OPT['check_size'] if preview else OPT['edge']
    samples=OPT['check_samples'] if preview else OPT['samples']
    items=('test',) if preview else ('sharp1','sharp2','test')
    dest=folder/batch
    dest.mkdir(exist_ok=True,parents=True)
    with shot('skin',size,samples) as s:
        cam=s.camera
        r=s.render
        r.image_settings.color_mode='RGB'
        r.image_settings.color_depth='16'
        r.use_persistent_data=True
        cc=s.cycles
        cc.use_animated_seed=False
        cc.use_adaptive_sampling=False
        for variant in ['incumbent','candidate']:
            option=result[variant]
            cam.matrix_world=Matrix(option['matrix'])
            dof=cam.data.dof
            dof.focus_distance=option['focus_m']
            dof.aperture_fstop=option['f_stop']
            box=[0,0,r.resolution_x,r.resolution_y] if preview else option['crops'][int(batch)]
            if not preview:
                r.use_border=True
                r.use_crop_to_border=True
                l,t,m,b=border(r.resolution_x,r.resolution_y,box)
                r.border_min_x,r.border_min_y=0.,0.
                r.border_max_x,r.border_max_y=m,b
                r.border_min_x,r.border_min_y=l,t
            for name in items:
                dof.use_dof=name=='test'
                cc.seed=OPT['seed']+dict(sharp1=12,sharp2=4928,test=73)[name]
                bpy.context.view_layer.update()
                image=dest/f'{variant}_{name}.png'
                receipt=image.with_suffix('.json')
                params=dict(active=dof.use_dof,seed=cc.seed,lens=cam.data.lens,stop=dof.aperture_fstop,
                     focus=dof.focus_distance,transform=np.asarray(cam.matrix_world).tolist(),samples=cc.samples,
                     box=box,width=size,camera=variant,name=name,device=cc.device,spec=digest(folder/'mapped.json'))
                if image.exists() and receipt.exists():
                    if read(receipt)!=dict(params,sha=digest(image)):
                        raise ValueError('Unexpected optical chart')
                    continue
                tmp=image.with_suffix('.partial.png')
                scene.render(tmp)
                write(receipt,dict(params,sha=digest(tmp)))
                tmp.replace(image)
        write(dest/'complete.json',dict(plan=digest(folder/'mapped.json'),device=cc.device))


if __name__=='__main__':
    run(Path(sys.argv[sys.argv.index('--')+1]).resolve())
