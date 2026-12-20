"""Compare the existing aperture and calibrated depth with two independent fixed-focus controls."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
from scripts import scene
from scripts.common import read,digest,write,ROOT
from scripts.macro_focus import OPT,survey,bracket,finished_panel
from scripts.render import shot
from scripts.plates import border


def run(folder,views):
    bpy.context.view_layer.update()
    data=survey(views)
    src=Path(bpy.data.filepath)
    key=dict(version=digest(src),options=OPT,focus=data,script=digest(ROOT/'scripts/macro_focus.py'))
    doc=folder/'study.json'
    if doc.is_file() and read(doc)['version']!=key['version']:
        raise ValueError('Another studio owns the aperture panels')
    write(doc,key)
    print('Focus',data,flush=True)
    if '--measure' in sys.argv:
        return
    for label in views:
        if label not in data:
            raise ValueError('No focus correspondences')
        target=data[label]
        choices=bracket(target,OPT[label].get('bracket',[]))
        with shot(label,OPT['width'],OPT['samples']) as s:
            r=s.render
            r.use_border=True
            r.use_crop_to_border=True
            r.use_persistent_data=True
            r.image_settings.color_mode='RGB'
            r.image_settings.color_depth='16'
            s.cycles.use_adaptive_sampling=False
            for i,box in enumerate(OPT[label]['crops']):
                if finished_panel(folder,label,i,OPT):
                    continue
                left,bottom,right,top=border(r.resolution_x,r.resolution_y,box)
                r.border_min_x,r.border_min_y=0.,0.
                r.border_max_x,r.border_max_y=right,top
                r.border_min_x,r.border_min_y=left,bottom
                dof=s.camera.data.dof
                for mode in ('point1','point2','incumbent',*choices):
                    pinhole=mode.startswith('point')
                    s.cycles.seed=OPT['seed']+dict(point1=0,point2=2267).get(mode,547)
                    setting=choices.get(mode,target['baseline'])
                    dof.focus_distance=setting['focus_m']
                    dof.aperture_fstop=setting['f_stop']
                    dof.use_dof=not pinhole
                    name='%s-%02d-%s'%(label,i,mode)
                    path=folder/(name+'.png')
                    record=path.with_suffix('.json')
                    params=dict(version=digest(folder/'study.json'),name=name,device=s.cycles.device,seed=s.cycles.seed,
                                dof=not pinhole,focus_m=dof.focus_distance,f_stop=dof.aperture_fstop)
                    if path.is_file() and record.is_file() and read(record)==dict(params,sha=digest(path)):
                        continue
                    tmp=path.with_suffix('.partial.png')
                    scene.render(tmp)
                    tmp.replace(path)
                    write(record,dict(params,sha=digest(path)))
                    print('Aperture',name,flush=True)
            dof.use_dof=True


if __name__=='__main__':
    a=sys.argv[sys.argv.index('--')+1:]
    run(Path(a[0]),[x for x in a[1:] if x in ('skin','eye')])
