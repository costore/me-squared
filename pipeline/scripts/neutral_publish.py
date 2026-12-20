"""Independent audit and delivery of the static identity-preserving rest estimate."""
import shutil
import numpy as np
from .common import CP,OUT,ROOT,digest,read,write
from .assembly import EDIT,SCULPT,headless
from . import neutral_fit

WORK=CP/'41_neutral'
OUTPUT=OUT/'neutral'
OPT=read(ROOT/'configs/neutral.json')
DOCUMENT='digital_human_neutral.blend'


def compare(a,b,opt=OPT):
    if a.shape!=b.shape or a.ndim!=3 or a.shape[-1]!=3 or not np.isfinite([a,b]).all():
        raise ValueError('Unmatched registration pair')
    dif=np.mean(abs(a.astype('d')-b.astype('d')),axis=-1)
    step=opt['block']
    # Include the entire image including non-aligned final blocks.
    blocks=np.array([dif[i:i+step,j:j+step].mean() for i in range(0,len(a),step)
                      for j in range(0,dif.shape[1],step)])
    return dict(mae=float(dif.mean()),tile=float(blocks.max()),q99=float(np.percentile(dif,99.)),
            ok=bool(dif.mean()<=opt['max_mae'] and blocks.max()<=opt['max_patch_mean']))


def wet_safe(prior,opt=OPT):
    return neutral_fit.wet_safe(prior,opt['tissue_ratio'])


def safe(report,frames,opt=OPT):
    if [t['value'] for t in frames]!=opt['blend_checks']:
        return False
    tol=opt['point_tolerance_mm']
    geom=report['distortion']
    return bool(max(report['pose_max_error_mm'],report['basis_error_after_mm'])<=tol
        and geom['flips']==0 and geom['min_area_ratio']>=opt['area_ratio'][0]
        and geom['max_area_ratio']<=opt['area_ratio'][1]
        and all(report['contacts'][side]['seated_mm'][-1]<=opt['limit_clearance_mm'] for side in 'RL')
        and frames[0]['contact']['strands']>0
        and all(not (s['flips'] or s['crossings']) and wet_safe(s.get('tissue',{}),opt)
              and s['motion_peak_error_mm']<=tol and
              s['contact']['globe_intersections']==s['contact']['incorrect_exits']==0
              and s['contact']['wet_contact_mm']<=opt['lash_limit_mm']
              and s['contact']['strands']==frames[0]['contact']['strands'] for s in frames))


def copy_checked(source,dest,checksum):
    if dest.is_file() and digest(dest)==checksum:
        return
    if digest(source)!=checksum:
        raise ValueError('Changed source document '+str(source))
    dest.parent.mkdir(exist_ok=True,parents=True)
    temp=dest.with_suffix('.part'+dest.suffix)
    shutil.copyfile(source,temp)
    if digest(temp)!=checksum:
        raise ValueError('Incomplete file copy')
    temp.replace(dest)


def restore(raw,site):
    site.mkdir(exist_ok=True,parents=True)
    if not (site/'basis.json').exists():
        headless('neutral basis',raw/EDIT,['scripts/probe_neutral.py'],site/'build.log',[site])
    proof=read(site/'basis.json')
    if proof['settings']!=OPT or proof['source']!=digest(raw/EDIT):
        raise ValueError('Different neutral settings or reference portrait')
    for file,key,tag in [(EDIT,'export','reopen'),(DOCUMENT,'neutral','reopen-neutral')]:
        if proof[key]!=digest(site/file):
            raise ValueError('Different calibrated Blender file')
        rec=site/(tag+'.json')
        if not rec.exists():
            headless('neutral '+tag,site/file,['tests/blender_neutral.py'],site/(tag+'.log'),[site])
        data=read(rec)
        if (data['sha']!=proof[key] or data['basis']!=digest(site/'basis.json')
                 or not safe(proof,data['frames'])):
            raise ValueError('Rest binding or physical inspection failed '+tag)
    return proof


def check_material(scene,maps,site):
    path=site/'round-trip.log'
    result=site/'round-trip.json'
    request=dict(portrait=digest(scene),maps=digest(maps))
    if not result.exists():
        headless('reopen bound portrait',scene,
            ['tests/blender_asset.py','tests/blender_publication_maps.py'],path,[maps])
        verification=[t for t in path.read_text().splitlines()
                       if t.startswith(('ASSET_OK ','MATERIAL_OK '))]
        if len(verification)!=2:
            raise ValueError('Bound head lost its material audit')
        write(result,dict(request=request,verified=verification))
    data=read(result)
    if data['request']!=request:
        raise ValueError('Unexpected portrait during material verification')
    return data['verified']


def tasks(opt=OPT):
    return tuple([kind+'-'+shot for shot in opt['paired'] for kind in ('old','photo')]
                 +['rest-'+shot for shot in dict.fromkeys(opt['views']+opt['paired'])])


def check_image(path,meta,opt=OPT):
    from .milestones import image_check
    role,view=path.stem.split('-',1)
    row=read(path.with_suffix('.json'))
    request=row['proof']
    size=opt['eye_size' if view=='eye' else 'size']
    samples=opt['eye_samples' if view=='eye' else 'samples']
    source=meta['source' if role=='old' else 'export']
    if (request!=dict(input=source,pose=float(role!='rest'),role=role,view=view,
            seed=opt['seed'],size=size,samples=samples,sha=digest(path)) or
            row['samples']!=samples or row['version']!=meta['version'] or row['device'] not in ['GPU','CPU']
            or max(image_check(path,row['resolution']))!=size):
        raise ValueError('Unexpected pose render '+path.stem)
    return row


def panels(site,proof,render=False):
    import cv2 as cv
    from .runtime import blender
    from .production_batches import on
    from .pixel_audit import guarantee,file as chroma
    folder=site/'renders'
    records={}
    for key in tasks():
        f=folder/(key+'.png')
        sidecar=f.with_suffix('.json')
        if render:
            source=site.parent/'source'/EDIT if key.startswith('old-') else site/EDIT
            def capture():
                blender('Static pose '+key,'probe_rest_views',folder,key,file=source,log=site/(key+'.log'))
            def expose(_):
                if key.split('-',1)[-1] in OPT['paired']:
                    # Both members of a pair must use a common rendering backend.
                    with on('CPU'):
                        capture()
                else:
                    capture()
            if not f.is_file() or not sidecar.exists() or 'proof' not in read(sidecar):
                expose([f])
            guarantee([f],expose,site/'quality-retries')
        elif not chroma(f)['ok']:
            raise ValueError('Chroma defect in '+key)
        records[key]=check_image(f,proof)
    results={}
    for label in OPT['paired']:
        keys=[key+'-'+label for key in ['old','photo','rest']]
        rows=[records[k] for k in keys]
        for attr in ['lens_mm','focus_m','camera_matrix','resolution','transform','device','threshold']:
            if any(row[attr]!=rows[0][attr] for row in rows):
                raise ValueError('Unmatched pose crop '+attr)
        def pixels(k):
            src=cv.imread(str(folder/(k+'.png')),-1)
            if src.dtype!=np.uint16 or src.ndim!=3 or src.shape[2]!=3:
                raise ValueError('Expected a 16-bit sensor control')
            return src.astype('f')/65535.
        a,b=map(pixels,keys[:2])
        same=compare(a,b)
        different=compare(b,pixels(keys[2]))
        if not same['ok'] or different['mae']<=same['mae']+.0002:
            raise ValueError('Rest-pose evidence did not preserve the registered image '+str((same,different)))
        results[label]=dict(unchanged=same,neutral=different)
    return results


def copy_proofs(site,output):
    output.mkdir(exist_ok=True,parents=True)
    for key in tasks():
        path=site/'renders'/(key+'.png')
        if not key.startswith('old-'):
            copy_checked(path,output/path.name,digest(path))
            meta=path.with_suffix('.json')
            copy_checked(meta,output/meta.name,digest(meta))


def materialize(folder,maps,work,output):
    """Keep the source, proof and two independent round-trip logs when rebuilding."""
    raw=work/'source'
    result=work/'rig'
    neutral=output/'neutral'
    basis=restore(raw,result)
    if digest(folder/'delta.npy')!=basis['delta'] or basis['version']!=folder.name:
        raise ValueError('Different measured identity')
    checks=check_material(result/EDIT,maps,result)
    copy_checked(result/EDIT,output/EDIT,basis['export'])
    copy_checked(result/DOCUMENT,neutral/DOCUMENT,basis['neutral'])
    source=read(raw/'sculpt.json')
    copy_checked(raw/SCULPT,output/SCULPT,source['sha'])
    write(output/'sculpt.json',source)
    meta=read(raw/'edit.json')
    write(output/'edit.json',dict(meta,sha=basis['export'],verified=checks,
            neutral=dict(root=basis['source'],binding=digest(result/'basis.json'),
                   offset=OPT['version'],document=basis['neutral'])))
    return result,basis


def install(folder,choice,maps):
    from .rear_release import prepare
    prepare(folder,choice,maps,WORK)
    site,basis=materialize(folder,maps,WORK,OUT)
    images=panels(site,basis,render=True)
    copy_proofs(site,OUTPUT)
    write(OUTPUT/'inspection.json',dict(frames=read(site/'reopen-neutral.json'),
            photo_unchanged=images,basis=basis,scope='Estimated neutral and registered photo pose. No facial animation test.'))
    print('Rest estimate',basis['restored_mm'],images,flush=True)


def validate(folder,work=WORK,destination=OUT):
    raw=work/'source'
    site=work/'rig'
    out=destination/'neutral'
    report=read(out/'inspection.json')
    basis=read(site/'basis.json')
    edit=read(destination/'edit.json')
    rig=edit['neutral']
    if (basis['settings']!=OPT or basis['version']!=folder.name or basis!=report['basis']
           or basis['delta']!=digest(folder/'delta.npy') or basis['export']!=digest(destination/EDIT)
           or rig['root']!=basis['source'] or digest(raw/EDIT)!=rig['root']
           or rig['binding']!=digest(site/'basis.json') or rig['document']!=basis['neutral']
           or basis['neutral']!=digest(out/DOCUMENT) or rig['offset']!=OPT['version']):
        raise ValueError('Wrong neutral geometry or document')
    for label,item in [('reopen','export'),('reopen-neutral','neutral')]:
        meta=read(site/(label+'.json'))
        if (meta['sha']!=basis[item] or meta['basis']!=rig['binding'] or not safe(basis,meta['frames'])
                 or (item=='neutral' and meta!=report['frames'])):
            raise ValueError('Unverified neutral document')
    pairs=panels(site,basis)
    for tag,row in pairs.items():
        for name,result in row.items():
            stored=report['photo_unchanged'][tag][name]
            if not all(np.isclose(v,stored[k],atol=1.e-9) for k,v in result.items()):
                raise ValueError('Static exposure comparison differs')
    for key in tasks():
        if not key.startswith('old-'):
            for suffix in ['.png','.json']:
                if digest(out/(key+suffix))!=digest(site/'renders'/(key+suffix)):
                    raise ValueError('Replaced static portrait evidence')
    return dict(document=DOCUMENT,attachments=len(basis['controls']),
             contact=basis['contacts'],poses=OPT['blend_checks'],photo_checks=pairs)
