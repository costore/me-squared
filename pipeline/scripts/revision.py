"""Incremental, validated edits of packed Cycles scenes.

A child starts at the last accepted parent and changes only the declared
attributes. The parent's geometry, optical paths, and curves are kept.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.common import CP,read,write,digest

WORK=CP/'feedback'


def request(base,target):
    info=read(target/'changes.json')
    if (info['parent']!=base.name or target.resolve()==base.resolve()
         or base.resolve().parent!=target.resolve().parent):
        raise ValueError('Invalid parent of incremental Blender edit')
    return dict(source=base.name,model=digest(base/'portrait.blend'),version=target.name,
                parameters=digest(target/'params.json'))


def reusable(folder,req):
    lemma=folder/'prepared.json'
    blend=folder/'portrait.blend'
    if not lemma.exists() or not blend.is_file():
        return False
    proof=read(lemma)
    return proof['input']==req and proof['sha']==digest(blend)


def edits(cfg):
    names=list(cfg.get('native',{}))
    if not names or set(names)-{'epithelium','strips','bridge','aperture_colour','cheeks','bristles','fibre_guard','balance','diameter','gloss','malar','scleral','labial_light','shaft_flow','alar_edge','beard_cut','follicular','brow_scatter','sightline','surface_response'}:
        raise ValueError('No registered edit')
    return names


def prepare(folder):
    import bpy
    from scripts import scene
    src=Path(bpy.data.filepath).resolve()
    req=request(src.parent,folder)
    s=bpy.context.scene
    if (src.name!='portrait.blend' or s['version']!=req['source'] or
            s.camera.name!='Camera • reference'):
        raise ValueError('Not the fitted capture scene')
    cfg=read(folder/'params.json')
    old=read(src.parent/'params.json')
    names=edits(cfg)
    if old.get('native'):
        # Previous stages are already realized in the packed parent.
        if cfg.get('inherited',[])[-1:]!=[old['native']]:
            raise ValueError('Missing native editing history')
    for key in names:
        if key=='sightline':
            from scripts.sightline import install
            install(folder,cfg['native'][key])
        if key=='brow_scatter':
            from scripts.brow_scatter import install
            install(folder,cfg['native'][key])
        if key=='follicular':
            from scripts.follicular import install
            install(folder,cfg['native'][key])
        if key=='beard_cut':
            from scripts.beard_cut import install
            install(folder,cfg['native'][key])
        if key=='alar_edge':
            from scripts.alar_edge import install
            install(folder,cfg['native'][key])
        if key=='shaft_flow':
            from scripts.shaft_flow import install
            install(folder,cfg['native'][key])
        if key in {'labial_light','surface_response'}:
            from scripts.labial_light import install
            install(folder,cfg['native'][key])
        if key=='scleral':
            from scripts.scleral import install
            install(folder,cfg['native'][key])
        if key=='malar':
            from scripts.malar import install
            install(folder,cfg['native'][key])
        if key=='gloss':
            from scripts.gloss import install
            install(folder,cfg['native'][key])
        if key=='diameter':
            from scripts.shaft_density import install
            install(folder,cfg['native'][key])
        if key=='balance':
            from scripts.direct_balance import install
            install(folder,cfg['native'][key])
        if key=='fibre_guard':
            from scripts.fibre_guard import install
            install(folder,cfg['native'][key])
        if key=='bristles':
            from scripts.bristles import install
            install(folder,cfg['native'][key])
        if key=='cheeks':
            from scripts.cheek_silhouette import install
            install(folder,cfg['native'][key])
        if key=='aperture_colour':
            from scripts.aperture_colour import install
            install(folder,cfg['native'][key])
        if key=='bridge':
            from scripts.bridge_fit import install
            install(folder,cfg['native'][key])
        if key=='strips':
            from scripts.ocular_strips import install
            install(folder,cfg['native'][key])
        if key=='epithelium':
            from scripts.epithelium import install
            install(folder,cfg['native'][key])
    bpy.context.preferences.filepaths.save_version=0
    s.cycles.samples=int(cfg['quality'])
    s['version']=folder.name
    s['parent_capture']=src.parent.name
    s.render.filepath='//matched.png'
    bpy.context.view_layer.update()
    scene.save(folder/'portrait.blend')
    write(folder/'prepared.json',dict(input=req,sha=digest(folder/'portrait.blend'),operations=names))


def confirm(folder):
    import bpy
    from scripts import scene
    parent=folder.parent/read(folder/'changes.json')['parent']
    src=Path(bpy.data.filepath).resolve()
    s=bpy.context.scene
    if (src!=folder/'portrait.blend' or not reusable(folder,request(parent,folder))
            or s['version']!=folder.name):
        raise ValueError('Scene was not prepared for this render')
    device=scene.device()
    s.render.image_settings.file_format='PNG'
    tmp=folder/'matched.partial.png'
    scene.render(tmp)
    tmp.replace(folder/'matched.png')
    head=bpy.data.objects['Head • portrait']
    write(folder/'scene.json',dict(objects=len(s.objects),device=device,
                hair_curves=sum(len(o.data.curves) for o in s.objects if o.type=='CURVES'),
                quads=len(head.data.polygons),images={i.name:bool(i.packed_file)
                    for i in bpy.data.images if i.source=='FILE'},blender=bpy.app.version_string,
                resolution=[s.render.resolution_x,s.render.resolution_y],parent=parent.name,
                source=digest(folder/'prepared.json')))


def trial(source,name,proposal,criterion,views):
    import time
    from .polish import candidate,trial as evaluate
    from .runtime import blender
    from .analyze_photos import selected
    start=time.monotonic()
    dst=WORK/name
    change=dst/'changes.json'
    if not change.is_file():
        dst,cfg=candidate(source,name)
        before=read(source/'metrics.json')
        if 'native' in cfg:
            cfg.setdefault('inherited',[]).append(cfg.pop('native'))
        detail=proposal(source,dst,cfg,selected()[0])
        edits(cfg)
        write(dst/'params.json',cfg)
        write(change,dict(parent=source.name,previous_loss=before['loss'],
                          updates=detail,rationale=proposal.__doc__))
    req=request(source,dst)
    if not reusable(dst,req):
        if (dst/'scene.json').exists():
            raise ValueError('A changed Blender edit would invalidate measured pixels')
        blender(name+'-prepare','revision','prepare',dst,file=source/'portrait.blend',log=dst/'prepare.log')
    if not reusable(dst,req):
        raise ValueError('Missing verified Blender revision')
    if not (dst/'matched.png').exists() or not (dst/'scene.json').exists():
        blender(name+'-confirm','revision','confirm',dst,file=dst/'portrait.blend',log=dst/'cycles.log')
    if read(dst/'scene.json')['source']!=digest(dst/'prepared.json'):
        raise ValueError('Stale portrait after native editing')
    cached='result' in read(change)
    result=evaluate(source,name,proposal,criterion,views)
    doc=read(change)
    if not cached:
        doc['result'].update(elapsed_s=round(time.monotonic()-start,3))
    if not doc['local_improved']:
        doc.update(accepted=False,override_reason='Local recheck failed')
        result=source
    write(change,doc)
    return result


def search(initial,selector,name,proposal,criterion,views,reason='',errors=()):
    """Publish a calibrated trial only after its image, feature and local rechecks."""
    src=WORK/read(WORK/(initial+'.json'))['best']
    target=WORK/(selector+'.json')
    if target.is_file() and read(target)['initial']==src.name:
        return read(target)
    best=src
    failed=[reason] if reason else []
    if not failed:
        try:
            best=trial(src,name,proposal,criterion,views.split())
        except errors as exc:
            failed.append(str(exc))
            work=WORK/name
            if work.exists():
                archive=WORK/'rejected'/name
                archive.mkdir(parents=True,exist_ok=True)
                i=0
                while (archive/str(i)).exists():
                    i+=1
                work.rename(archive/str(i))
    out=dict(initial=src.name,best=best.name,skipped=failed,local_gate=True)
    write(target,out)
    print('Final decision',name,'selected',best.name,(' | '+' / '.join(failed)) if failed else '',flush=True)
    return out


if __name__=='__main__':
    action,area=sys.argv[sys.argv.index('--')+1:]
    {'prepare':prepare,'confirm':confirm}[action](Path(area).resolve())
