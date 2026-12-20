"""Registration and direct Cycles exposures from the reopened eight-scene file."""
from . import portrait_folio as folio
from .common import ROOT,OUT,digest,read,write
from .journal import signature
import numpy as np

OPT=read(ROOT/'configs/folio-plate.json')


def frame(sensor,long_edge):
    if len(sensor)!=2 or min(*sensor,long_edge)<1:
        raise ValueError('Invalid film dimensions')
    return [round(long_edge*x/max(sensor)) for x in sensor]


def agrees(actual,expected):
    if not expected or not set(expected).issubset(actual) or not {'sensor','matrix','lens','response'}.issubset(expected):
        raise ValueError('Missing camera registration')
    eps=OPT['camera_epsilon']
    for key,ref in expected.items():
        got=actual[key]
        if key=='sensor':
            if got[:2]!=ref[:2]:
                return False
        elif key=='response':
            if got[:2]!=ref[:2] or not np.allclose(got[2:],ref[2:],atol=eps,rtol=0):
                return False
        elif key in ('matrix','lens','focus','threshold','aperture'):
            if not np.allclose(got,ref,atol=eps,rtol=0):
                return False
        elif got!=ref:
            return False
    return True


def overview(original,plate):
    """Large registration, lighting and framing errors. Detail is tested separately."""
    import cv2 as cv
    for im in [original,plate]:
        if im is None or im.dtype!=np.uint16 or im.ndim!=3 or im.shape[2]!=3:
            raise ValueError('Original 16-bit Cycles plate required')
    edge=min(OPT['check_edge'],max(original.shape[:2]),max(plate.shape[:2]))
    dims=tuple(frame(original.shape[1::-1],edge))
    def filtered(im):
        a=cv.resize(im,dims,interpolation=cv.INTER_AREA).astype('f')/65535.
        return cv.GaussianBlur(a,(0,0),OPT['check_blur'])
    old,new=filtered(original),filtered(plate)
    span=np.abs(old-new).mean(axis=2)
    out=dict(mean=float(span.mean()),p98=float(np.percentile(span,98.)),
            area_10_percent=float(np.mean(span>.1)))
    return dict(**out,within=all(out[k]<=limit for k,limit in OPT['limits'].items()),
                edge=edge,delta_rgb=(new-old).mean((0,1))[::-1].tolist())


def reference(key):
    spec=folio.OPT['assignments'][key]
    source=spec['take']
    if key in OPT['columns']:
        name='diffusion/portrait' if key=='feature' else 'editorial/'+source
        record=read(folio.PAGE.parent/(name+'.json'))
        folder=ROOT/record['folder']
        q=read(folder/'plan.json')
        m,t,c=q['measurement']['camera'],q['trial'],q['full']
        expected=dict(matrix=m['matrix'],lens=t['lens'],focus=m['distance_m'],aperture=t['aperture'],
             sensor=['VERTICAL',36.],dof=True,frame=[c['width'],c['height']],glasses=t['glasses'],
             response=[m['response'],m['look'],t['exposure'],1.],samples=c['spp'],seed=c['seed'],threshold=c['threshold'])
        return expected,c['side'],c['border']
    q=read(OUT/'renders'/(source+'.json'))
    cfg=q['request']
    fit='HORIZONTAL' if key in ('eye','skin','match') else 'VERTICAL'
    look='None' if key=='match' else read(folio.PAGE.parent/'iris-flash/transport.json')['camera']['look']
    expected=dict(matrix=q['camera_matrix'],lens=q['lens_mm'],focus=q['focus_m'],sensor=[fit,36.],
          frame=q['resolution'],dof=q['dof'],glasses=key not in ('eye','skin'),
          response=[q['transform'],look,q['exposure'],q['gamma']],samples=q['samples'],
          seed=q['seed'],threshold=q['threshold'])
    return expected,cfg['maximum'],cfg['margin']


def define(kind,proof,rule,model,key):
    ref,tile,margin=reference(key)
    if not agrees(proof,ref):
        raise ValueError('Mismatch against the previously measured '+key)
    preview=folio.OPT['preview']
    if kind=='preview':
        edge=preview['edge']
        tile,margin=edge,0
        samples,threshold,seed=[preview[k] for k in ('samples','threshold','seed')]
    elif kind=='native':
        edge=OPT['native_edge']
        samples,threshold,seed=[proof[k] for k in ('samples','threshold','seed')]
    else:
        raise ValueError('Unsupported exposure')
    code=lambda k:digest(ROOT/'scripts'/(k+'.py'))
    return dict(kind=kind,worker=code('probe_folio_plate'),plates=code('plates'),runtime=code('scene'),
          scene=rule['title'],proof=proof,source=model,view=key,long_edge=edge,frame=frame(ref['frame'],edge),
          samples=samples,seed=seed,threshold=threshold,maximum=tile,margin=margin)


def expose(model,folder,plan):
    from . import production_batches as queue,plates
    from .runtime import blender
    key=plan['view']
    root=folder/'tiles'/key
    dest=folder/'renders'/(key+'.png')
    if plates.fresh(dest,plan):
        return
    w,h=plan['frame']
    jobs=plates.layout(w,h,plan['maximum'],plan['margin'])
    q=plan['proof']
    meta=dict(request=plan,image=dest.name,source=model.name,scene=plan['scene'],version=folio.OPT['version'],
         samples=plan['samples'],threshold=plan['threshold'],seed=plan['seed'],eye=q['camera'],lens_mm=q['lens'],
         focus_m=q['focus'],dof=q['dof'],position_m=[r[3] for r in q['matrix'][:3]],camera_matrix=q['matrix'],
         resolution=plan['frame'],transform=q['response'][0],gamma=q['response'][3],exposure=q['response'][2],tiles=jobs)
    marker=root/'manifest.json'
    if not marker.is_file():
        write(marker,meta)
    if read(marker)!=meta:
        raise ValueError('Existing plate manifest changed')
    history=[]
    done=queue.tile_list(root,plan)
    while not all(done):
        device=queue.backend(queue.preferred(),history)
        tasks=queue.next_block(done,queue.OPT['tiles'])
        tag='group-%03d'%tasks[0]
        with queue.on(device):
            blender(plan['kind']+'-'+key+'-'+tag,'probe_folio_plate',root,*tasks,file=model,log=root/(tag+'.log'))
        done=queue.tile_list(root,plan)
        history.append(queue.receipt(root,tasks,done,3))
    plates.stitch(root,dest,plan)


def develop(root,kind):
    from . import region_pairs,pixel_audit
    import cv2 as cv
    cv.setNumThreads(3)
    stamp=root/'sealed.json'
    model=root/'portrait.blend'
    trial=read(root/'assembly.json')
    proof=read(stamp)
    if (digest(root/'assembly.json')!=proof['source'] or digest(model)!=proof['asset']
        or trial['settings']!=folio.OPT or
        not folio.matches(proof['shots'],folio.OPT['assignments'],proof['textures'])):
        raise ValueError('Full scene registration required')
    keys=OPT[kind+'_first']
    if set(keys)!=set(proof['shots']) or len(keys)!=len(proof['shots']):
        raise ValueError('Scene list incomplete')
    schedule={k:define(kind,proof['shots'][k],folio.OPT['assignments'][k],proof['asset'],k) for k in keys}
    if kind=='native':
        pilot,verdict=develop(root,'preview')
        if not verdict['passed']:
            raise ValueError('Review previews before native exposures')
    folder=root/(kind+'-'+signature(digest(stamp),schedule,[])[:15])
    results={}
    for key,p in schedule.items():
        ref=trial['rigs'][folio.OPT['assignments'][key]['take']]
        old=ROOT/ref['picture']
        if digest(old)!=ref['image']:
            raise ValueError('Different original plate')
        image=folder/'renders'/(key+'.png')
        def shoot(paths):
            for path in paths:
                expose(model,folder,schedule[path.stem])
        shoot([image])
        audit=pixel_audit.guarantee([image],shoot,folder/'quality-retries',tiles=folder/'tiles')[image.name]
        row=read(image.with_suffix('.json'))
        if (row['request']!=p or row['bits']!=16 or audit['sha']!=row['sha256']
            or row['resolution']!=p['frame'] or row['samples']!=p['samples'] or row['seed']!=p['seed']):
            raise ValueError('Unexpected Cycles frame format')
        check=region_pairs.camera(key,folder/'tiles',folder/'renders')
        write(folder/(key+'-edges.json'),check)
        delta=overview(cv.imread(str(old),-1),cv.imread(str(image),-1))
        results[key]=dict(donor=ref['image'],image=row['sha256'],device=row['device'],tiles=row['tile_count'],
                  seconds=row['seconds'],overview=delta,edges=digest(folder/(key+'-edges.json')),
                  metadata=digest(image.with_suffix('.json')),passed=check['passed'] and delta['within'])
        print('Actual',kind,key,row['device'],'mean',round(delta['mean'],6),
              'p98',round(delta['p98'],5),results[key]['passed'],flush=True)
    summary=dict(folder=folder.relative_to(ROOT).as_posix(),input=digest(stamp),source=proof['asset'],kind=kind,
             review=OPT,plates=results,passed=all(x['passed'] for x in results.values()))
    write(folder/'summary.json',summary)
    write(folio.PAGE/trial['label']/(kind+'.json'),summary)
    return folder,summary
