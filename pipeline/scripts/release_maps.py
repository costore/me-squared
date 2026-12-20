"""Publish the actual skin channels from the winning material, with provenance."""
import os,shutil
import cv2 as cv
import numpy as np
from .common import CP,CONFIG,REPORT,TEX,DATA,read,write,digest

KEYS=('base_color','normal','displacement','micro_normal','roughness','specular','subsurface')


def channels(selected,mat,base=CP,tex=TEX):
    if not mat.get('rebaked'):
        raise ValueError('A registered displacement bake is required')
    hi=base/mat.get('bake_dir','09_sculpt')/'baked'
    source=dict(base_color=selected/'albedo.png',normal=hi/'normal.png',displacement=hi/'displacement.png')
    for k in ['roughness','specular','subsurface']:
        p=selected/(k+'.png')
        source[k]=p if p.exists() else tex/p.name
    epi=mat.get('epidermis',{})
    if epi:
        source['film']=base/epi['map']
    if mat.get('pores') and (selected/'pores.png').exists():
        source['pores']=selected/'pores.png'
    source['micro_normal']=base/epi['detail']['map'] if epi.get('detail') else tex/'micro_normal.png'
    return source


def inspect(path,size):
    raw=cv.imread(str(path),cv.IMREAD_UNCHANGED)
    if raw is None or raw.shape[:2]!=(size,size) or raw.dtype not in [np.uint8,np.uint16]:
        raise ValueError('Damaged map or incorrect size at '+str(path))
    lo,hi=int(raw.min()),int(raw.max())
    if hi-lo<2:
        raise ValueError('No variation on map '+str(path))
    return dict(sha256=digest(path),channels=1 if raw.ndim==2 else raw.shape[2],
        width=size,height=size,bits=raw.dtype.itemsize*8,code_range=[lo,hi])


def unpack_height(values,full_range_m,strength):
    return (values-.5)*full_range_m*1000.*strength


def write_source(src,dst):
    if dst.exists() and digest(src)==digest(dst):
        return
    tmp=dst.with_suffix('.pending.png')
    shutil.copyfile(src,tmp)
    tmp.replace(dst)


def components(high,destination,size):
    """Separate source fields before bounded_detail's local safety limiter."""
    from .bake import bake
    from .generate_textures import png,pad,_gutter
    with np.load(high/'registered.npz') as surface:
        v,n,q,uv=[surface[k] for k in ('v','n','q','uv')]
    result={}
    gutter=None
    with np.load(high/'height_sources.npz') as fields:
        for key,label in [('photo','photo_estimate'),('procedural','inferred')]:
            path=destination/(label+'.png')
            d=fields[key].astype('f')
            magnitude=CONFIG['textures']['displacement_mm']
            _,disp,ok=bake(v,n,n,q,uv,d,size)
            if not gutter:
                gutter=_gutter(ok,24)
            png(path,.5+pad(disp,ok,indices=gutter)/(2*magnitude),16)
            result[label]=dict(**inspect(path,size),rms_mm=np.sqrt(np.mean(d**2)),peak_mm=abs(d).max(),
                           clipped_texels=int(np.sum(abs(disp)>magnitude)))
        diff=fields['actual']-fields['photo']-fields['procedural']
        result['after_limiter_difference_rms_mm']=np.sqrt(np.mean(diff**2))
    return result


def publish(selected,destination=TEX/'final'):
    from .generate_textures import load_level
    from .mesh_audit import seam_statistics
    cv.setNumThreads(4)
    destination.mkdir(exist_ok=True,parents=True)
    mat=read(selected/'params.json')['material']
    high=CP/mat.get('bake_dir','09_sculpt')
    topo=read(high/'topology.json')
    if topo['delta_sha']!=digest(selected/'delta.npy'):
        raise ValueError('The bake belongs to a different head')
    paths=channels(selected,mat)
    size=CONFIG['textures']['size']
    results={}
    seams={}
    _,_,q,uv=load_level(0,1)
    for k,path in paths.items():
        target=destination/(k+'.png')
        write_source(path,target)
        info=inspect(target,size)
        if info['sha256']!=digest(path):
            raise ValueError('Publication changed map bytes')
        expected=3 if k in ('base_color','normal','micro_normal','film') else 1
        if info['channels']!=expected or (k in ('normal','displacement') and info['bits']!=16):
            raise ValueError('Incorrect channel count or precision on '+k)
        info.update(source=path.relative_to(DATA).as_posix(),space='sRGB' if k=='base_color' else 'Non-Color')
        results[k]=info
        if k in ('base_color','roughness','specular','subsurface','displacement'):
            im=cv.imread(str(target),cv.IMREAD_UNCHANGED)
            field=im.astype('f')/np.iinfo(im.dtype).max
            seams[k]=seam_statistics(q,uv,field)
            if k=='displacement':
                h=unpack_height(field,topo['full_range_m'],mat['relief'])
                info.update(effective_mm=[float(h.min()),float(h.max())])
    provenance=destination/'evidence'
    provenance.mkdir(exist_ok=True)
    fields=components(high,provenance,size)
    for k in ('observation','visibility'):
        write_source(TEX/(k+'.png'),provenance/(k+'.png'))
        fields[k]=inspect(provenance/(k+'.png'),size)
    data=dict(selected=selected.name,active=results,seams_code_values_255=seams,
        seams_method='Mean and tail absolute channel discrepancy at duplicated UV coordinates of the same control vertices. Normals are not compared across rotated tangent frames.',
        evidence=fields,bake_dir=mat.get('bake_dir','09_sculpt'),gains=mat,
        source_conventions=dict(midpoint=.5,full_range_m=topo['full_range_m'],normal='Tangent +Y (OpenGL)',
        scalp='Curves and inferred pigment',base_color='Approximate diffuse reflectance, tone and lighting remain partially coupled.',
        inferred='Added anatomical priors, synthetic roughness and pore relief. Not a scan of the subject.',
        photo_estimate='Estimated relief from photo cues before local limiting. Not metrology.',
        observation='Confidence in original skin projection. Not a measurement of the subsequent synthetic detail.',
        use='Use only the final displacement for the editable head. The sculpt already contains true vertex displacements.'))
    write(destination/'manifest.json',data)
    return data
