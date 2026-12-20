"""Apply and measure the same candidate Curves in a crop or in a saved packed portrait."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
import numpy as np
from scripts import scene,tufts,revision
from scripts.common import CP,digest,read,write


def editor(spec):
    path=CP/spec['file']
    if digest(path)!=spec['sha']:
        raise ValueError('Modified hair siblings')
    with np.load(path) as pack:
        sites=dict(pack)
    obj=next(o for o in bpy.data.objects if o.type=='CURVES' and o.get('region')=='scalp')
    prior=obj.data
    size=len(prior.curves)
    if size!=spec['initial']:
        raise ValueError('Changed hair source')
    def array(attr,field,width):
        record=prior.attributes[attr].data
        a=np.empty(len(record)*width,'f')
        record.foreach_get(field,a)
        return a
    p=(array('position','vector',3).reshape(size,-1,3)@scene.BASIS*1000.).astype('f')
    r=array('radius','value',1).reshape(p.shape[:2])*1000.
    c=array('Filament pigment','value',1)
    def apply(mode):
        points,radii,dye,counts=tufts.mix(p,r,c,sites,mode)
        if mode is None:
            obj.data=prior
            return counts
        previous=obj.data
        data=bpy.data.hair_curves.new('Scalp • measured flow')
        data.add_curves([points.shape[1]]*len(points))
        data.set_types(type='CATMULL_ROM')
        a=data.attributes
        a['position'].data.foreach_set('vector',np.ascontiguousarray(scene.world(points),'f').ravel())
        a.new('radius','FLOAT','POINT').data.foreach_set('value',np.ascontiguousarray(radii*.001,'f').ravel())
        a.new('Filament pigment','FLOAT','CURVE').data.foreach_set('value',np.ascontiguousarray(dye,'f'))
        labels=(np.arange(len(points))>=size).astype('i')
        a.new('Inferred neighbour','INT','CURVE').data.foreach_set('value',labels)
        data.materials.append(prior.materials[0])
        obj.data=data
        obj['growth_note']=spec['caveat']
        data.update_tag()
        bpy.context.view_layer.update()
        if previous!=prior and previous.users==0:
            bpy.data.hair_curves.remove(previous)
        return counts
    return apply


def measure(lab):
    path=lab/'plan.json'
    spec=read(path)
    s=bpy.context.scene
    r=s.render
    if (digest(bpy.data.filepath)!=spec['model'] or [r.resolution_x,r.resolution_y]!=spec['resolution'] or
            s.camera.name!='Camera • reference' or s['version']!=spec['version']):
        raise ValueError('Different portrait camera')
    device=scene.device()
    s.cycles.seed=spec['seed']
    s.cycles.samples=spec['samples']
    s.cycles.use_animated_seed=False
    s.cycles.use_adaptive_sampling=False
    r.use_border=True
    r.use_crop_to_border=False
    r.use_persistent_data=True
    r.image_settings.color_depth='16'
    r.border_min_x,r.border_max_x,r.border_min_y,r.border_max_y=spec['border']
    apply=editor(spec['guides'])
    rows=[]
    for i,mode in enumerate(spec['trials']):
        image=lab/f'{i:03d}.png'
        meta=image.with_suffix('.json')
        if not image.exists():
            trial=apply(mode)
            partial=image.with_suffix('.partial.png')
            scene.render(partial)
            row=dict(device=device,sha=digest(partial),plan=digest(path),number=i,
                     lens=s.camera.data.lens,position=[list(row) for row in s.camera.matrix_world],statistics=trial)
            write(meta,row)
            partial.replace(image)
        rows.append(read(meta))
        print('Frequency proof',i,mode,flush=True)
    write(lab/'series.json',rows)


def prepare(folder):
    src=Path(bpy.data.filepath)
    req=revision.request(src.parent,folder)
    cfg=read(folder/'params.json')
    spec=cfg['native']['tufts']
    if bpy.context.scene['version']!=req['source'] or not cfg['inherited'][-1]==read(src.parent/'params.json')['native']:
        raise ValueError('Detached hair layer')
    result=editor(spec['guide'])(spec['mode'])
    geom=next(o for o in bpy.data.objects if o.type=='CURVES' and o.get('region')=='scalp').data
    with np.load(CP/cfg['hair_variant']/'scalp.npz') as pack:
        p=pack['positions']
        r=pack['radii']
    c=np.load(CP/cfg['optical_scene']['filament']['scalp']['file'])
    for key,prop,reference,units in [('position','vector',scene.world(p),1.),('radius','value',r,.001),
                                     ('Filament pigment','value',c,1.)]:
        original=np.asarray(reference).ravel()*units
        a=np.empty(len(original),'f')
        geom.attributes[key].data.foreach_get(prop,a)
        if not np.allclose(a,original,rtol=2.e-6,atol=1.e-8):
            raise ValueError('Blender tuft attributes differ from the edit '+key)
    bpy.context.preferences.filepaths.save_version=0
    s=bpy.context.scene
    s.cycles.samples=int(cfg['quality'])
    s['version']=folder.name
    s['parent_capture']=src.parent.name
    s.render.filepath='//matched.png'
    bpy.context.view_layer.update()
    scene.save(folder/'portrait.blend')
    write(folder/'prepared.json',dict(input=req,sha=digest(folder/'portrait.blend'),operations=['tufts'],statistics=result))


if __name__=='__main__':
    op,lab=sys.argv[sys.argv.index('--')+1:]
    {'study':measure,'prepare':prepare}[op](Path(lab))
