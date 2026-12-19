"""Register inferred follicular ostia to individual guide exits in metric space.

The relief and pigmentation immediately around an opening are procedural.
No claim of measured pore shape or a recoverable individual beard follicle.
"""
import numpy as np
from scipy.spatial import cKDTree
from .common import ROOT,CP,CONFIG,read,write,digest
from .regions import linear,srgb
from .stubble import contacts,conflicts,compare

OPT=read(ROOT/'configs/ostia.json')


def relief(pts,sites,opt=OPT):
    """Normalized union of elongated depressions with a low, flushed rim."""
    tree=cKDTree(sites['xyz'])
    result=np.zeros((4,len(pts)),dtype='f')
    for i in range(0,len(pts),84000):
        p=pts[i:i+84000]
        d,ix=tree.query(p,k=4,workers=5,distance_upper_bound=.46)
        ix=np.minimum(ix,tree.n-1)
        v=p[:,None,:]-sites['xyz'][ix]
        w=.043+.79*sites['radius'][ix]
        dt=(v*sites['tangent'][ix]).sum(-1)
        dz=(v*sites['normal'][ix]).sum(-1)
        ds=np.sqrt(np.maximum(0.,np.sum(v*v,axis=-1)-dt*dt-dz*dz))
        r=np.sqrt((dt/(opt['stretch']*w))**2+(ds/w)**2)
        keep=(d<.46)*(abs(dz)<.185)*sites['strength'][ix]*np.exp(-(dz/.073)**2)*np.clip((.46-d)/.09,0.,1.)
        pit=keep*np.exp(-r**2)
        ring=keep*np.exp(-((r-1.72)/.46)**2)
        core=pit.max(1)
        edge=ring.max(1)*(1.-core)
        h=-opt['depth_mm']*core+opt['collar_mm']*edge
        pigment=(pit*(1.-.72*sites['reflectance'][ix])).max(1)
        blush=(ring*sites['warmth'][ix]).max(1)
        result[:,i:i+len(p)]=np.stack([h,core,pigment,blush])
    return tuple(result)


def retouch(pts,maps,sites,opt=OPT):
    _,core,pigment,blush=relief(pts,sites,opt)
    gain=np.exp(blush[:,None]*opt['blush']-pigment[:,None]*opt['darken'])
    color=srgb(linear(maps['albedo'])*gain)
    return dict(albedo=color,roughness=maps['roughness']+.041*core-.013*blush,
                specular=maps['specular']-.021*core+.018*blush)


def candidates(sites):
    tree=cKDTree(sites['xyz'])
    def lookup(pts):
        in_box=((pts[:,2]>12.)&(pts[:,1]<30.)&(pts[:,1]>-90.))
        result=np.zeros(len(pts),bool)
        result[in_box]=tree.query(pts[in_box],workers=5,distance_upper_bound=.54)[0]<.54
        return result
    return lookup


def surface(base,high,sites,opt=OPT):
    import os,shutil
    from .final_bake import bake_displacements
    high.mkdir(exist_ok=True)
    src=base/'registered.npz'
    mesh=high/'registered.npz'
    if not mesh.exists():
        try:
            os.link(src,mesh)
        except OSError:
            shutil.copyfile(src,mesh)
    if digest(src)!=digest(mesh):
        raise ValueError('Old control surface')
    report=read(base/'topology.json')
    registration=read(base/'inspection.json')
    registration.update(source=high.parent.name,ostia_parent=base.relative_to(CP).as_posix())
    write(high/'inspection.json',registration)
    with np.load(mesh) as m:
        v,q,n,uv=[m[k] for k in ('v','q','n','uv')]
    with np.load(base/'height_sources.npz') as data:
        observed=data['photo']
        art=data['procedural']
    original=np.load(base/'portrait_sculpt.npy')
    chosen=candidates(sites)(original)
    update,core,_,_=relief(original[chosen],sites,opt)
    art[chosen]=art[chosen]*(1.-.433*core)+update
    keys=np.flatnonzero(chosen)
    np.savez_compressed(high/'apertures.npz',index=keys,procedural=update,boundary=core)
    bake_displacements(high,report,registration,v,n,q,uv,observed,art,CONFIG['textures']['displacement_mm'])
    changed=np.load(high/'portrait_sculpt.npy')
    movement=np.sum((changed-original)*n,axis=1)
    tips=cKDTree(original).query(sites['xyz'])[1]
    supported=(movement[tips]<-.001)
    measurements=dict(selected_vertices=len(keys),adjusted_vertices=int(np.sum(abs(movement)>.0005)),
        sculpt_pit_count=int(supported.sum()),roots=len(supported),supported_fraction=supported.mean(),
        opening_change_mm=np.percentile(movement[tips],[1,10,50,90,99]),height_mm=np.percentile(movement,[0,100]),
        inferred=True,method='Local wells oriented by individual shafts, with a capped union for overlapping edges.')
    write(high/'pits.json',measurements)
    return measurements


def register(parent,cfg,skin,opt):
    from .coverage import read_hair
    p,r=read_hair(parent,'beard')
    sites=contacts(p,r,skin)
    info=cfg['optical_scene']['filament']['beard']
    pigment=np.load(CP/info['file'])
    if len(pigment)!=len(p) or digest(CP/info['file'])!=info['sha']:
        raise ValueError('Missing hair pigment')
    rng=np.random.default_rng(opt['seed'])
    # Soften the intervention at the finest, unresolved vellus-like shafts.
    strength=np.clip((sites['radius']/.049)**.64,.21,1.)*rng.uniform(.82,1.13,len(p))
    sites.update(strength=strength,reflectance=pigment,warmth=rng.uniform(.21,1.04,len(p)))
    return sites


class WeakSupport(ValueError):
    pass


def proposal(parent,folder,cfg,view):
    """Register soft follicular openings to actual beard emergences, add faint pigmentation and bake the high surface. The openings are inferred from the groom."""
    from .surface_atlas import process
    from .anchor import Contact,seat
    from .stubble import separate,OPT as thresholds
    from .lash_fit import revise
    source=CP/cfg['material']['bake_dir']
    if read(source/'topology.json')['delta_sha']!=digest(parent/'delta.npy'):
        raise ValueError('Different sculpt')
    sites=register(parent,cfg,Contact.surface(source),OPT)
    np.savez_compressed(folder/'sites.npz',**sites)
    high=folder/'sculpt'
    if not (high/'pits.json').exists():
        surface(source,high,sites)
    detail=read(high/'pits.json')
    q=read(high/'topology.json')
    if q['triangle_reversals'] or q['backfacing_normals'] or q['non_neighbor_intersections'] or q['bake_coverage']<.997:
        raise ValueError('Invalid geometry')
    if detail['supported_fraction']<OPT['min_resolved_fraction']:
        raise WeakSupport('Too few exits resolved by the sculpt')
    retouched=process(parent,folder,source,candidates(sites),lambda p,m:retouch(p,m,sites),
                      keys=('albedo','roughness','specular'))
    cfg['material']['bake_dir']=high.relative_to(CP).as_posix()
    skin=Contact.surface(high)
    opt=read(ROOT/'configs/anchor.json')
    def adjust(key,v,r):
        v,log=seat(v,skin,*opt[key],opt['repeat']+2)
        if log['after']['unattached'] or log['after']['submerged_tips']:
            raise WeakSupport('Cannot reseat '+key)
        if key=='beard':
            v,spacing=separate(v,r,skin)
            c=contacts(v,r,skin)
            dist=np.linalg.norm(c['xyz']-sites['xyz'],axis=1)
            log['spacing']=spacing
            log['median_mm']=np.median(dist)
            log['p95_mm']=np.percentile(dist,95)
        return v,r,log
    seated=revise(parent,folder,cfg,adjust)['diagnostics']
    cfg['quality']=OPT['samples']
    write(folder/'treatment.json',dict(contact=seated,sculpt=detail,texture=retouched))
    return dict(geometry=detail,controls=OPT,texture=retouched,contact=seated)


def criterion(parent,folder,before,after):
    ok,quality=compare(parent,folder,before,after,OPT)
    data=read(folder/'treatment.json')
    rec=data['contact']['beard']
    valid=(rec['spacing']['final']['collisions']<=OPT['max_overlaps'] and rec['p95_mm']<.045
           and data['sculpt']['opening_change_mm'][2]<-.001)
    return ok and valid,dict(geometry_contact=valid,**quality)


if __name__=='__main__':
    import sys
    from .surface_pass import search
    from .feedback import WORK
    parent=WORK/read(WORK/'stubble.json')['best']
    cfg=read(parent/'params.json')
    reason='' if 'beard' in cfg['optical_scene'].get('filament',{}) else 'No measured whiskers'
    search(sys.modules[__name__],'stubble','ostia','p120_ostia','face right45 skin bare_face',reason,
           errors=(WeakSupport,))
