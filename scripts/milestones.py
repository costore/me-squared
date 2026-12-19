"""Per-stage artifact checks. A non-empty file alone never marks a completed fit."""
from pathlib import Path
from PIL import Image
import numpy as np
from .common import CP,TEX,ROOT,REPORT,read,write,digest,CONFIG


def image_check(path,expected=None):
    with Image.open(path) as img:
        w,h=img.size
        if expected is not None and list(expected)!=[w,h]:
            raise ValueError('Image dimensions disagree with render manifest '+str(path))
        img.thumbnail((300,300))
        im=np.asarray(img.convert('RGB')).astype('f')
        if not np.isfinite(im).all() or np.max(np.std(im,axis=(0,1)))<1.:
            raise ValueError('Constant image '+str(path))
    return [w,h]


def geometry_check(folder):
    report=read(folder/'fit.json')
    count=len(report['cameras'])
    if count<1 or count!=len(report['metrics']):
        raise ValueError('Missing fit')
    with np.load(folder/'geometry.npz') as geo:
        for name,shape in [('neutral',(26719,3)),('posed',(count,26719,3))]:
            v=geo[name]
            if v.shape!=shape or not np.isfinite(v).all() or np.ptp(v,axis=-2).min()<.05:
                raise ValueError('Non-finite or collapsed head')
    if any(not np.isfinite(v['features_mean_px']) for v in report['metrics']):
        raise ValueError('Invalid geometric fit error')
    for c in report['cameras']:
        rot=np.asarray(c['rotation'])
        if not np.allclose(rot@rot.T,np.eye(3),atol=1.e-5) or not c['focal_px']>0.:
            raise ValueError('Degenerate pinhole camera')
    return dict(views=count,metrics=report['metrics'])


def texture_check():
    report=read(REPORT/'skin.json')
    if report['triangle_reversals'] or report['backfacing_after_detail'] or report['bake_coverage_on_low_uv']<.994:
        raise ValueError('Skin bake failed registration checks')
    maps={}
    for name in ['roughness','specular','subsurface','displacement','micro_normal','normal','base_color']:
        path=TEX/(name+'.png')
        with Image.open(path) as tex:
            if tuple(tex.size)!=(CONFIG['textures']['size'],)*2:
                raise ValueError('Unexpected material size')
            extrema=tex.getextrema()
            if name=='displacement' and (tex.mode not in ('I;16','I') or extrema[0]==extrema[1]):
                raise ValueError('Missing high-resolution signed height channel')
            maps[name]=dict(dimensions=tex.size,mode=tex.mode,extrema=extrema)
    return maps


def record(name):
    folder=CP/name
    if name in ('01_pca','02_contour','03_relief'):
        extra=geometry_check(folder)
        reference=read(folder/'fit.json')
        changes=reference['changes']
        image='clay.png'
        project='head.blend'
    elif name=='05_skin':
        extra=texture_check()
        changes=dict(parent='03_relief',operation='Project and de-light visible skin, displace high surface, bake tangent and height maps. Render a skin-only proof.')
        project,image='skin.blend','skin.png'
    elif name in ('06_features','06_features/first'):
        extra=read(folder/'fit.json')
        changes=dict(parent='05_skin',operation='Fit optical axes, layered corneal and iris surfaces, modeled oral cavity and removable optical hardware if observed.')
        if name.endswith('/first'):
            changes['state']='Initial hardware study'
        if len(extra['eyes'])!=2 or any(e['radius']<1 for e in extra['eyes']):
            raise ValueError('Invalid optical fit')
        if extra['glasses']:
            image_check(folder/'uncovered.png')
        project,image='optics.blend','optics.png'
    else:
        raise ValueError(name)
    dim=image_check(folder/image)
    if (folder/project).stat().st_size<50000:
        raise ValueError('Incomplete saved model')
    if not (folder/'metrics.json').exists() or not (folder/'comparison.png').exists():
        from .evaluate import evaluate
        evaluate(folder,image)
    m=read(folder/'metrics.json')
    if m['render_size']!=dim or m['render']!=image:
        raise ValueError('Camera check failed')
    write(folder/'changes.json',dict(checkpoint=name,operation=changes,
             model=project,render=image,diagnostic=True,
             limits='Construction proof. Incomplete anatomy or missing materials may invalidate appearance scores.',
             measured_objective=m['loss']))
    write(folder/'verification.json',dict(structure=extra,model_sha256=digest(folder/project),
              render_sha256=digest(folder/image),resolution=dim))
    print('Validated',name,dim,flush=True)


if __name__=='__main__':
    import sys
    for key in sys.argv[1:]:
        record(key)
