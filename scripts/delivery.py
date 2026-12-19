"""Link a verified portrait to studio proofs, portable assets and original Cycles images."""
from pathlib import Path
import math,os
import numpy as np
from .common import CP,ROOT,OUT,TEX,REPORT,CONFIG,read,write,digest
from .assembly import current,make,interchange,quality,EDIT,SCULPT,GLB,SCENES,DELIVERY
from .milestones import image_check
from .movie import FRAMES,MOVIE
from .runtime import blender,python


STUDIO=CP/'16_portraits'
PROOFS=CP/'27_plates'
RENDERS=OUT/'renders'
LIGHTING=read(ROOT/'configs/studio-search.json')


def check_camera(fit,proof):
    """Check the calibrated transform in metres, horizontal film gate and actual raster."""
    basis=np.asarray([[1.,0.,0.],[0.,0.,-1.],[0.,1.,0.]])
    rotation=basis@np.asarray(fit['rotation']).T
    eye=(basis@np.asarray(fit['origin_mm']))/1000.
    matrix=np.eye(4)
    matrix[:3,:3],matrix[:3,3]=rotation,eye
    w,h=proof['resolution']
    if (proof['eye']!='Camera • reference' or
        not np.allclose(matrix,proof['camera_matrix'],atol=2.e-6,rtol=0.) or
        not np.allclose(eye,proof['position_m'],atol=2.e-6,rtol=0.) or
        not math.isclose(proof['lens_mm'],fit['focal_px']*36./fit['width'],abs_tol=.0001) or
        abs(h*fit['width']/fit['height']-w)>.501):
        raise ValueError('Camera does not coincide with the original fit')


def choose_lights(data,spec,sha):
    rows=data['scores']
    names=[r['name'] for r in rows]
    base=[x['name'] for x in spec['options']]
    count=len(names)-len(base)
    if (not names or count<0 or count>spec['max_adaptive'] or
            names!=base+['optical_%02d'%(i+1) for i in range(count)] or
            len(set(names))!=len(names) or not all(math.isfinite(r['result']) for r in rows) or
            data['stop'] not in ('plateau','budget') or data['source']!=sha or
            data['best']!=min(rows,key=lambda x:x['result'])['name'] or data['profile']['name']!=data['best']):
        raise ValueError('Invalid studio sweep or unverified chosen profile')
    return names


def validate_studio_record(score,scene,change,metric,profile,sha,model,best):
    name=score['name']
    if (scene['shared_geometry']!=sha or scene['illumination']!=name or model!=scene['base']
        or change['name']!=name or profile!=change['settings'] or change['accepted']!=best
        or metric['identity_cosine']!=score['identity'] or not math.isfinite(score['result'])
        or metric['studio_cost']!=score['result'] or metric['studio_cost']!=change['result']['loss']):
        raise ValueError('Studio version mismatch '+name)


def studio_profiles(src,base,config,render=False):
    if not config.get('reverse_trace'):
        return config
    from .studio_reflex import OPT,candidates,trials,trace
    folder=base/'rays'
    options=config['options']
    if render:
        positions=trace(src,folder,options)
        data=np.load(folder/'paths.npy')
    else:
        spec=folder/'paths.json'
        reference=next(p for p in options if p['name']==OPT['anchor'])
        meta=read(folder/'directions.json')
        paths=folder/'paths.npy'
        solution=read(folder/'positions.json')
        if (read(spec)!=dict(scene=digest(src),options=OPT,profile=reference) or
            meta['params']!=digest(spec) or meta['hash']!=digest(paths) or
            solution['source']!=meta['hash']):
            raise ValueError('Optical placement is stale')
        positions=solution['candidates']
        data=np.load(paths)
        if data.ndim!=2 or data.shape[1]!=11 or len(data)<100 or not np.isfinite(data).all():
            raise ValueError('Insufficient light path data')
        fresh=candidates(data,OPT)
        if (len(fresh)!=len(positions) or any(
                not np.allclose(a['location'],b['location']) or a['size']!=b['size'] or
                not np.isclose(a['score'],b['score']) for a,b in zip(fresh,positions))):
            raise ValueError('Optical solution changed without recomputing return paths')
    from .portrait_meter import profiles as metered
    fitted=metered(src,base,options,positions,render)
    from . import rebound
    lower=rebound.trials(fitted,rebound.positions(data)) if fitted else []
    return dict(config,options=options+trials(options,positions)+fitted+lower)


def light_search():
    from .portraits import run
    from .macro_focus import resolve
    folder=current()
    make(folder,STUDIO/'source',keys=('edit',))
    src=STUDIO/'source'/EDIT
    run(src,base=STUDIO,spec=studio_profiles(src,STUDIO,LIGHTING,True))
    resolve(STUDIO,render=True)


def inspect_lights(src,base,version,config=LIGHTING):
    from .pipeline import files_in
    selection=read(base/'selected.json')
    sha=digest(src)
    config=studio_profiles(src,base,config)
    names=choose_lights(selection,config,sha)
    scheduled={p['name']:p for p in config['options']}
    fit=read(CP/'03_relief/fit.json')['cameras'][0]
    for row,name in zip(selection['scores'],names):
        place=base/name
        params=read(place/'params.json')
        profile=params['profile']
        if name in scheduled and profile!=scheduled[name]:
            raise ValueError('Light calibration does not match its schedule')
        chosen=name==selection['best']
        validate_studio_record(row,read(place/'scene.json'),read(place/'changes.json'),
              read(place/'metrics.json'),profile,sha,version,chosen)
        if ((chosen and profile!=selection['profile']) or params['render']!=config['render']
                or not (place/'portrait.blend').is_file() or (place/'portrait.blend').stat().st_size<1024**2):
            raise ValueError('Unverified portrait setting '+name)
        if config.get('paired_controls'):
            from .studio_quality import verified
            doc=read(place/'metrics.json')
            paired=read(place/'studio-quality.json')
            if (doc['paired']!=paired or not verified(paired,digest(place/'retest/stability.json'),
                                                   doc['single_cost'],score['result'])):
                raise ValueError('Inconsistent studio glare or identity control')
            record=read(place/'retest/stability.json')
            if (record['spec']['inputs']['portrait']!=digest(place/'matched.png') or
                   record['runs']['portrait']['identity']!=paired['alignment']):
                raise ValueError('Wrong studio alignment evidence')
        image_check(place/'comparison.png')
        for shot,edge in config['render']['sizes'].items():
            r=read(place/(shot+'.json'))
            size=image_check(place/(shot+'.png'),r['resolution'])
            if max(size)!=edge or r['version']!=version or r['samples']!=config['render']['samples']:
                raise ValueError('Incorrect proof '+shot)
            if shot=='matched':
                check_camera(fit,r)
    from .macro_focus import resolve
    return files_in(base),dict(version=version,best=selection['best'],trials=len(names),stop=selection['stop'],
                               macro=resolve(base))


def publication_targets():
    return [OUT/EDIT,OUT/SCULPT,OUT/'edit.json',OUT/'sculpt.json',TEX/'final']


def assemble():
    from .release_maps import publish
    folder=current()
    publish(folder)
    make(folder,OUT,choice=STUDIO/'focus/selected.json',maps=TEX/'final/manifest.json')


def inspect_publication(folder,output,tex,choice):
    from .release_maps import KEYS,inspect
    selection=read(choice)
    maps=read(tex/'manifest.json')
    if maps['selected']!=folder.name or not set(KEYS)<=maps['active'].keys():
        raise ValueError('Incomplete published textures')
    for group,path in [('active',tex),('evidence',tex/'evidence')]:
        for key,rec in maps[group].items():
            if isinstance(rec,dict):
                actual=inspect(path/(key+'.png'),CONFIG['textures']['size'])
                if any(v!=rec[k] for k,v in actual.items()):
                    raise ValueError('Detected change in '+key)
    source=digest(folder/'portrait.blend')
    objects={}
    for key,filename in SCENES.items():
        rec=read(output/(key+'.json'))
        if selection.get('macro',{})!=rec.get('focus',{}):
            raise ValueError('Camera focus did not use the approved apertures')
        stamp=rec['origin']
        if (rec['version']!=folder.name or rec['studio']!=selection['best'] or
                rec['sha']!=digest(output/filename) or stamp['parent']!=source or
                stamp['material']!=digest(tex/'manifest.json') or stamp['studio']!=digest(choice)
                or rec['file']!=filename or len(rec['scenes'])!=2 or rec['hair_curves']<=0
                or len(rec['verified'])<2 or not rec['verified'][0].startswith('ASSET_OK ')
                or not rec['verified'][1].startswith('MATERIAL_OK ')):
            raise ValueError('Missing Blender reopening or material audit '+key)
        objects[key]=rec['quads']
    if not (20000<=objects['edit']<=100000 and 1000000<=objects['sculpt']<=5000000):
        raise ValueError('Inconsistent mesh count')
    return dict(quads=objects,material=list(maps['active']),version=folder.name,studio=selection['best'])


def publication_check():
    from .pipeline import files_in
    summary=inspect_publication(current(),OUT,TEX/'final',STUDIO/'focus/selected.json')
    return files_in(*publication_targets()),summary


def glb_targets():
    return [OUT/GLB,OUT/Path(GLB).with_suffix('.json'),REPORT/'khronos.json']


def glb_check():
    from .glb_audit import verify
    outputs=glb_targets()
    model,record,log=outputs
    meta=read(record)
    doc=read(log)
    validation=meta['khronos']
    status=verify(model)
    if (meta['source']!=digest(OUT/EDIT) or status['sha256']!=meta['sha256'] or
        not meta['reimport'].startswith('GLB_OK ') or
        (validation is not None and (validation['numErrors'] or doc['issues']['numErrors'])) or
        (validation is None and not doc.get('skipped'))):
        raise ValueError('Inconsistent or invalid glTF')
    return outputs,meta


def shots():
    seen=set()
    machine=read(REPORT/'environment.json')
    for item in DELIVERY['stills']:
        name=item['view']
        if name in seen or name in ('','.','..') or Path(name).name!=name:
            raise ValueError('Invalid shot list')
        seen.add(name)
        cfg=quality(CONFIG['render'],item,DELIVERY['tiles'],machine['available_bytes'],
                    machine['render']['cycles']=='HIP')
        yield OUT/(SCULPT if item.get('sculpt') else EDIT),name,cfg


def stills():
    from .production_batches import plate
    for source,name,options in shots():
        data=plate(source,name,**options,storage=PROOFS,out=RENDERS)
        print(name,data['resolution'],data['seconds'],data['device'],flush=True)


def check_plate(path,req,version):
    from .plates import fresh,layout
    if not fresh(path,req):
        raise ValueError('Changed plate or Blender file')
    data=read(path.with_suffix('.json'))
    view=req['view']
    name='front' if view in ('clay','wireframe') else view.removeprefix('bare_')
    camera='Camera • reference' if view=='reference' else 'Portrait • '+name
    scene='02 • Photo match' if view=='reference' else '01 • Portrait'
    w,h=image_check(path,data['resolution'])
    with path.open('rb') as inp:
        header=inp.read(26)
    tiles=layout(w,h,req['maximum'],req['margin'])
    audit=data['audit']
    if (header[:8]!=b'\x89PNG\r\n\x1a\n' or header[24]!=16 or header[25]!=2 or
            data['bits']!=16 or data['samples']!=req['samples'] or data['version']!=version or
            data['image']!=path.name or data['scene']!=scene or data['eye']!=camera or
            data['source']!=req['name'] or data['tile_count']!=len(tiles) or
            [r['index'] for r in data['regions']]!=list(range(len(tiles))) or
            not all(r['seconds']>0 for r in data['regions']) or
            max(w,h)!=req['long_edge'] or not 0<=audit['overlap_mae']<=.014 or audit['min_support']<.99 or
            (len(tiles)>1 and req['margin']>0 and audit['overlap_pixels']<=0)):
        raise ValueError('Invalid resolution, scene or tile audit '+view)
    if view=='reference':
        check_camera(read(CP/'03_relief/fit.json')['cameras'][0],data)
    return data


def still_targets():
    return [PROOFS]+[RENDERS/(d['view']+ending) for d in DELIVERY['stills'] for ending in ('.png','.json')]


def still_check():
    from .plates import request
    version=read(OUT/'edit.json')['version']
    rows={}
    for source,name,spec in shots():
        req=request(source,name,spec['edge'],spec['samples'],spec['maximum'],spec['margin'])
        rec=check_plate(RENDERS/(name+'.png'),req,version)
        rows[name]={k:rec[k] for k in ('resolution','seconds','audit','device')}
    # Tiles are caches. Invalidation of an expendable tile need not invalidate a complete image.
    return still_targets()[1:],rows


def turntable():
    from .production_batches import orbit
    from .framing import plan
    base=CONFIG['render']
    data=plan(CP/'feedback'/read(OUT/'edit.json')['version'],FRAMES,base['frames'],base['orbit'])
    orbit(OUT/EDIT,FRAMES,dict(base,orbit=data['track']))
    python('movie','movie')


def movie_targets():
    return [FRAMES,MOVIE,MOVIE.with_suffix('.json'),MOVIE.with_suffix('.png')]


def movie_check():
    doc=read(MOVIE.with_suffix('.json'))
    config=CONFIG['render']
    framing=read(FRAMES/'framing.json')
    if (not framing['check']['valid'] or framing['track']!=doc['scene']['settings'] or
        framing['model']!=doc['scene']['version'] or framing['check']['frames']!=config['frames']):
        raise ValueError('Unverified orbital framing')
    if (doc['scene']['source_digest']!=digest(OUT/EDIT) or doc['frames']!=config['frames'] or
        doc['poses_verified']!=doc['frames'] or doc['fps']!=config['fps'] or
        doc['dimensions'][1]!=config['video_size'] or doc['min_psnr_db']<29 or
        doc['sha256']!=digest(MOVIE)):
        raise ValueError('Turntable metadata or validation mismatch')
    image_check(MOVIE.with_suffix('.png'))
    return movie_targets()[1:]+[FRAMES/'framing.json',FRAMES/'track.json'],{k:doc[k] for k in ('frames','duration_s','dimensions','min_psnr_db','total_render_s')}


def stages():
    from .pipeline import step
    from . import quality_report
    cfg=ROOT/'configs'
    tests=ROOT/'tests'
    common=[cfg/'delivery.json',cfg/'studio.json',tests/'blender_asset.py',cfg/'macro-focus.json']
    return [
        step('studio',light_search,
             lambda:inspect_lights(STUDIO/'source'/EDIT,STUDIO,current().name),
             lambda:[STUDIO],'delivery portraits studio_quality stability studio assembly publish photography studio_sweep render glare studio_reflex studio_paths portrait_meter rebound probe_softbox probe_layers incident_layers probe_glass trace_reflection focus_study macro_focus plates',
             ['render'],common+[cfg/'studio-quality.json',cfg/'stability.json',cfg/'studio-search.json',cfg/'portraits.json',cfg/'studio-reflex.json',
                                cfg/'studio-fit.json',cfg/'rebound.json',cfg/'portrait-meter.json',cfg/'incident-layers.json']),
        step('assembly',assemble,publication_check,publication_targets,
             'assembly publish release_maps mesh_audit credits macro_focus',['textures','render'],
             common+[tests/'blender_publication_maps.py']),
        step('glb',interchange,glb_check,glb_targets,'export_glb glb_audit assembly',['glb'],
             [tests/'blender_glb.py',ROOT/'scripts/check_glb.cjs',cfg/'glb/package-lock.json',cfg/'glb/package.json']),
        step('stills',stills,still_check,still_targets,'render plates regions_cycles delivery production_batches',['render'],[cfg/'delivery.json',cfg/'batches.json']),
        step('turntable',turntable,movie_check,movie_targets,'turntable movie studio production_batches framing coverage',['render'],[cfg/'batches.json',cfg/'framing.json']),
        step('report',lambda:python('report','quality_report'),quality_report.validate,quality_report.managed,
             'quality_report evaluate stability appearance_metrics',['render'],
             [cfg/'review.json',cfg/'appearance-metrics.json',cfg/'stability.json',quality_report.TEMPLATE])]
