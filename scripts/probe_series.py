"""Render local regions for temporary, non-accumulating object or shader edits."""
import sys,bpy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.common import digest,read,write
from scripts import scene


def operator(spec):
    if spec['operation']=='chin_return':
        from scripts.chin_return import control
        return control(spec['common'])
    if spec['operation']=='sightline':
        from scripts.sightline import control
        return control(spec['common'])
    if spec['operation']=='brow_scatter':
        from scripts.brow_scatter import control
        return control(spec['common'])
    if spec['operation']=='follicular':
        from scripts.follicular import control
        return control(spec['common'])
    if spec['operation']=='beard_cut':
        from scripts.beard_cut import control
        return control(spec['common'])
    if spec['operation']=='alar_edge':
        from scripts.alar_edge import control
        return control(spec['common'])
    if spec['operation']=='shaft_flow':
        from scripts.shaft_flow import control
        return control(spec['common'])
    if spec['operation']=='labial_light':
        from scripts.labial_light import control
        return control(spec['common'])
    if spec['operation']=='scleral':
        from scripts.scleral import control
        return control(spec['common'])
    if spec['operation']=='gloss':
        from scripts.gloss import control
        return control(spec['common'])
    if spec['operation']=='shaft_density':
        from scripts.shaft_density import control
        return control(spec['common'])
    if spec['operation']=='support':
        return lambda trial:dict(unchanged=True)
    if spec['operation']=='bristles':
        from scripts.bristles import control
        return control(spec['common'])
    if spec['operation']=='aperture_colour':
        from scripts.aperture_colour import control
        return control(spec['common'])
    if spec['operation']=='bridge':
        from scripts.bridge_fit import control
        return control(spec['common'])
    raise ValueError('Unregistered optical series')


def measure(lab):
    req=lab/'plan.json'
    cfg=read(req)
    if cfg['model']!=digest(bpy.data.filepath):
        raise ValueError('Unknown source scene')
    dev=scene.device()
    sc=bpy.context.scene
    r=sc.render
    if cfg['resolution']!=[r.resolution_x,r.resolution_y] or r.resolution_percentage!=100:
        raise ValueError('Scale changed')
    sc.cycles.samples=cfg['samples']
    sc.cycles.seed=cfg['seed']
    sc.cycles.use_animated_seed=False
    sc.cycles.use_adaptive_sampling=False
    r.image_settings.color_depth='16'
    r.use_border=True
    r.use_persistent_data=True
    r.use_crop_to_border=False
    r.border_min_x,r.border_max_x,r.border_min_y,r.border_max_y=cfg['border']
    fn=operator(cfg)
    rows=[]
    for i,trial in enumerate(cfg['trials']):
        file=lab/f'{i:03d}.png'
        proof=file.with_suffix('.json')
        if not file.is_file():
            info=fn(trial)
            bpy.context.view_layer.update()
            tmp=file.with_suffix('.partial.png')
            scene.render(tmp)
            row=dict(number=i,sha=digest(tmp),plan=digest(req),device=dev,geometry=info,
                     lens=sc.camera.data.lens,position=[list(v) for v in sc.camera.matrix_world])
            write(proof,row)
            tmp.replace(file)
        row=read(proof)
        if row['plan']!=digest(req) or row['number']!=i or row['sha']!=digest(file):
            raise ValueError('Changed experimental exposure')
        rows.append(row)
        print('Profile',i,dev,flush=True)
    write(lab/'series.json',rows)


if __name__=='__main__':
    measure(Path(sys.argv[sys.argv.index('--')+1]))
