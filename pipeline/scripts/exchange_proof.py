"""Compare the real GLB import to the editable model under identical Cycles conditions."""
from pathlib import Path
import os
import numpy as np
from .common import ROOT,BLENDER,read,write,digest
from .pixel_audit import file as pixelcheck

SET=read(ROOT/'configs/exchange-proof.json')


def confirm_pair(work,shot,expected):
    import cv2 as cv
    images={}
    rows={}
    hashes={}
    for role in ('native','imported'):
        folder=work/role
        path=folder/(shot+'.png')
        meta=read(path.with_suffix('.json'))
        pixels=cv.imread(str(path),cv.IMREAD_UNCHANGED)
        sha=digest(path)
        if (meta['render_role']!=role or meta['source_sha']!=expected[role] or meta['image_sha']!=sha
                or pixels is None or pixels.ndim!=3 or pixels.shape[2]!=3 or pixels.dtype!=np.uint16
                or not pixelcheck(path)['ok'] or list(pixels.shape[1::-1])!=meta['resolution']):
            raise ValueError('Inconsistent exchange proof '+role)
        rows[role]=meta
        images[role]=pixels.astype('f')/65535.
        hashes[role]=sha
    for field in ('device','samples','eye','resolution','version','lens_mm','camera_matrix','transform',
                  'focus_m','threshold','seed','look','image_settings','exposure','source_scene'):
        if rows['native'].get(field)!=rows['imported'].get(field):
            raise ValueError('Mismatch in '+field)
    err=np.abs(images['native']-images['imported'])
    return dict(sha=hashes,size=rows['native']['resolution'],mae=float(np.mean(err)),
                p95=float(np.percentile(err,95.)),maximum=float(np.max(err)))


def reuse_control(base,work,spec):
    """Copy a previously rendered native control only when its complete receipt matches."""
    import shutil
    request=base/'request.json'
    old=read(request)
    sha=digest(request)
    if (old['hashes']['native']!=spec['hashes']['native'] or old['worker']!=spec['worker'] or
            old['settings']!=spec['settings']):
        raise ValueError('The native scene, renderer or shot settings changed')
    src=base/'native'
    dst=work/'native'
    receipt=read(src/'complete.json')
    if receipt['role']!='native' or receipt['request']!=sha:
        raise ValueError('Mismatched original render')
    items=[]
    for shot,edge in spec['settings']['shots'].items():
        image=src/(shot+'.png')
        row=read(image.with_suffix('.json'))
        if (row['request']!=sha or row['source_sha']!=spec['hashes']['native'] or
                row['source_scene']!=row['source_sha'] or row['render_role']!='native' or
                row['image_sha']!=digest(image) or not pixelcheck(image)['ok'] or
                row['samples']!=spec['settings']['samples'] or row['seed']!=spec['settings']['seed']
                or row['device']!='CPU' or max(row['resolution'])!=edge):
            raise ValueError('Mismatched native plate '+shot)
        items.extend([image,image.with_suffix('.json')])
    dst.mkdir(parents=True,exist_ok=True)
    for path in items+[src/'complete.json']:
        out=dst/path.name
        if not out.exists():
            tmp=out.with_suffix(out.suffix+'.tmp')
            shutil.copyfile(path,tmp)
            tmp.replace(out)
        if digest(out)!=digest(path):
            raise ValueError('Another native render occupies '+str(dst))
    return sha


def run(glb,work,settings=SET,scene=None,anchor=None):
    from .runtime import execute
    from .evaluate import evaluate
    from .analyze_photos import selected
    from .glb_audit import verify
    glb=Path(glb).resolve()
    blend=glb.with_suffix('.blend') if scene is None else Path(scene).resolve()
    work=Path(work).resolve()
    proof=verify(glb)
    expected={'native':digest(blend),'imported':digest(glb)}
    doc=work/'request.json'
    spec=dict(settings=settings,glb=str(glb),source=str(blend),hashes=expected,
            worker=digest(ROOT/'scripts/probe_exchange.py'))
    if anchor is not None:
        anchor=Path(anchor).resolve()
        spec['control']=dict(original=str(anchor),request=digest(anchor/'request.json'))
    if doc.exists() and read(doc)!=spec:
        raise ValueError('A previous GLB receipt already occupies this folder')
    write(doc,spec)
    native_key=reuse_control(anchor,work,spec) if anchor is not None else digest(doc)
    for role in settings['roles']:
        folder=work/role
        if not (folder/'complete.json').is_file():
            args=[BLENDER,'-b','-t',str(settings['threads']),'--factory-startup','--disable-autoexec',blend,
                  '--python-exit-code','1','--python',ROOT/'scripts/probe_exchange.py','--',doc,role]
            execute(args,folder/'cycles.log','Exchange rendering '+role,dict(os.environ,PORTRAIT_DEVICE='CPU'))
        row=read(folder/'complete.json')
        req=native_key if role=='native' else digest(doc)
        if any(read(folder/(k+'.json'))['request']!=req for k in settings['shots']):
            raise ValueError('Unknown render lineage')
        if (row['request']!=req or row['role']!=role
           or (role=='imported' and row['meshes']!=proof['meshes'])):
            raise ValueError('Cannot verify evaluated geometry')
    results={k:confirm_pair(work,k,expected) for k in settings['shots']}
    camera=selected()[0]
    rows={}
    for role in settings['roles']:
        row=evaluate(work/role,'reference.png',camera)
        rows[role]=dict(identity=row['identity_cosine'],landmarks=(row.get('render_landmarks') or {}).get('mean_px'),
             delta_e=row['regions']['skin']['delta_e76'],silhouette=row.get('head_silhouette_iou'),loss=row['loss'])
    write(work/'comparison.json',dict(proof=proof,request=digest(doc),versions=rows,difference=results))
    return rows
