"""Separate optical occluders by paired Cycles renders. No edited state is saved as a candidate."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from scripts.common import ROOT,CP,read,write,digest
WORK=CP/'feedback'
OPT=read(ROOT/'configs/spectacle-shadow.json')


def components():
    classes={'rim':['Eyewire','Inner bevel'],'optics':['Lens'],'support':['Nose rest','Pad arm',
                'Pad screw','Pad socket'],'side':['Temple','Earpiece','Hinge','Pivot pin']}
    return dict({'Bridge':'bridge'},**{name+'.'+side:key for key,names in classes.items()
                              for name in names for side in ['R','L']})


def hidden(groups,name):
    if name in ('original','no_rim_shadow','no_optics_shadow'):
        return []
    if name=='unobstructed':
        return list(groups)
    if name not in groups.values():
        raise ValueError('Unknown ablation group')
    return [k for k,g in groups.items() if g==name]


def line_weights(photo,test,region,px):
    from scripts.regions import smooth,blur
    err=blur(photo-test,1.24*px)
    narrow=err-blur(err,8.2*px)
    return (region*smooth((err-.019)/OPT['bright_cut'])*smooth((narrow-.004)/.047)).astype('f')


def measure(target,test,w):
    if w.sum()<=.01 or w.shape!=target.shape or test.shape!=target.shape:
        raise ValueError('Unmeasurable line')
    gap=(target-test)*255.
    mean=lambda x:float(np.average(x,weights=w))
    return dict(mean=mean(test*255.),residual=mean(abs(gap)),dark=mean(np.maximum(gap,0.)),
                reference=mean(target*255.),area=float(w.sum()))


def probe(folder):
    import bpy
    from scripts import scene
    from scripts.build_glasses import GROUP
    file=folder/'request.json'
    cfg=read(file)
    if cfg['model']!=digest(bpy.data.filepath):
        raise ValueError('Changed illumination ablation')
    s=bpy.context.scene
    r=s.render
    dev=scene.device()
    if cfg['resolution']!=[r.resolution_x,r.resolution_y] or r.resolution_percentage!=100:
        raise ValueError('Reference lens changed')
    groups=components()
    objects={o.name:o for o in bpy.data.collections[GROUP].objects if not o.hide_render}
    if set(objects)!=set(groups):
        raise ValueError('Different eyewear components '+str(sorted(set(objects)^set(groups))))
    cast={key:o.visible_shadow for key,o in objects.items()}
    settings=cfg['settings']
    s.cycles.samples=settings['samples']
    s.cycles.seed=settings['seed']
    s.cycles.use_animated_seed=False
    s.cycles.use_adaptive_sampling=False
    r.use_persistent_data=True
    r.image_settings.color_depth='16'
    r.use_border=True
    r.use_crop_to_border=False
    r.border_min_x,r.border_max_x,r.border_min_y,r.border_max_y=cfg['border']
    rows=[]
    for condition in settings['conditions']:
        cut=hidden(groups,condition)
        path=folder/(condition+'.png')
        meta=path.with_suffix('.json')
        if not path.exists():
            for k,obj in objects.items():
                obj.hide_render=k in cut
                obj.visible_shadow=cast[k] and condition!='no_'+groups[k]+'_shadow'
            bpy.context.view_layer.update()
            temp=path.with_suffix('.partial.png')
            scene.render(temp)
            write(meta,dict(model=cfg['model'],request=digest(file),image=digest(temp),device=dev,
                 removed=cut,condition=condition,without_shadow=[k for k,v in objects.items() if not v.visible_shadow],
                 camera=[list(x) for x in s.camera.matrix_world],lens=s.camera.data.lens))
            temp.replace(path)
        stamp=read(meta)
        if stamp['request']!=digest(file) or digest(path)!=stamp['image'] or stamp['device']!=dev:
            raise ValueError('Unmatched diagnostic exposure')
        rows.append(stamp)
    write(folder/'exposures.json',rows)


def capture(parent,lab,view,opt=OPT):
    from scripts.runtime import blender
    from scripts.waterline import border
    a=np.concatenate([np.array(mark['path']) for mark in view['ann']['nose_cast_edges']])
    scale=view['row']['face_width_px']/710.
    size=list(view['rgb'].shape[1::-1])
    pad=opt['margin']*scale
    lo=np.floor(a.min(0)-[pad+64.*scale,pad*2]).astype('i')
    hi=np.ceil(a.max(0)+[pad+45.*scale,pad+39.*scale]).astype('i')
    box=np.r_[np.maximum(0,lo),np.minimum(hi,size)].tolist()
    request=dict(model=digest(parent/'portrait.blend'),settings=opt,box=box,resolution=size,border=border(box,size))
    file=lab/'request.json'
    if not file.exists():
        write(file,request)
    if request!=read(file):
        raise ValueError('Modified ablation request')
    if not (lab/'exposures.json').exists():
        blender('Diagnose eyewear shadow','spectacle_shadow',lab,file=parent/'portrait.blend',log=lab/'cycles.log')
    return dict(count=len(read(lab/'exposures.json')),box=box)


if __name__=='__main__':
    probe(Path(sys.argv[sys.argv.index('--')+1]))
