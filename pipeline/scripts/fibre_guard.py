"""A cheek edit must stay at the cheeks. Detect rare bad rays away from all edited guides."""
import numpy as np
from .common import ROOT,CP,read,write,digest

OPT=read(ROOT/'configs/fibre-guard.json')
WORK=CP/'feedback'


def escaped(base,result,inside,opt=OPT):
    if (base.shape!=result.shape or base.shape[:2]!=inside.shape or not inside.any()
            or not np.isfinite(base).all() or not np.isfinite(result).all()):
        raise ValueError('Unusable support mask')
    field=np.abs(np.mean(base-result,axis=2))
    hits=(field>opt['threshold'])&inside
    active=hits.any(0)
    valid=np.nonzero(inside.any(0))[0]
    blocks=np.array_split(active[valid],opt['blocks'])
    bins=sum(int(row.sum()>1) for row in blocks)
    width=len(valid)
    fault=bins>=opt['min_blocks'] and active.sum()>width*opt['max_affected_fraction']
    return dict(fault=bool(fault),columns=active.sum(),bins=bins,pixels=hits.sum(),width=width,
                average=field[inside].mean(),maximum=field[inside].max())


def check_guides(p,r,counts,opt=OPT):
    if p.ndim!=3 or p.shape[2]!=3 or len(counts)!=2 or len(p)!=sum(counts) or r.shape!=p.shape[:2]:
        raise ValueError('Invalid records')
    lengths=np.linalg.norm(np.diff(p,axis=1),axis=2).sum(1)
    low,high=opt['length_bounds_mm']
    signed=p[:,:,0]*np.repeat([-1.,1.],counts)[:,None]
    if (not np.isfinite(p).all() or not np.isfinite(r).all() or np.min(signed)<opt['min_tangent_mm']
            or lengths.min()<low or lengths.max()>high or r.max()>opt['radius_limit_mm'] or r.min()<=0.):
        raise ValueError('Misplaced guide')
    return dict(length_max=lengths.max(),length_min=lengths.min(),clearance_mm=signed.min(),
          maximum_radius_mm=r.max(),count=len(p))


def install(folder,spec):
    import bpy
    from . import scene
    group=next(o for o in bpy.data.objects if o.type=='CURVES' and o.get('region')=='beard')
    g=group.data
    cfg=read(folder/'params.json')
    with np.load(CP/cfg['hair_variant']/'beard.npz') as data:
        p,r=data['positions'],data['radii']
    off=np.empty(len(g.curve_offset_data),'i')
    g.curve_offset_data.foreach_get('value',off)
    if not np.array_equal(off,np.arange(len(p)+1)*p.shape[1]):
        raise ValueError('Curve offset table changed')
    values=np.empty(p.size,'f')
    g.attributes['position'].data.foreach_get('vector',values)
    delta=np.max(abs(scene.world(p).ravel()-values))
    radii=np.empty(r.size,'f')
    g.attributes['radius'].data.foreach_get('value',radii)
    width_error=np.max(abs(.001*r.ravel()-radii))
    if delta>.00000011 or width_error>.00000011:
        raise ValueError('Curves not registered to saved material')
    meta=read(folder/'bristles.json')
    added=meta['added']
    audit=check_guides(p[-added:],r[-added:],meta['sides'])
    audit.update(position_error_m=delta,radius_error_m=width_error,offset_count=len(off))
    write(folder/'strand_check.json',audit)


def support(view):
    # Width along the measured frontal silhouette. Cut off both tangent zones.
    xy=np.asarray(view['ann']['outline'])
    (x,y),(r,b)=xy.min(0),xy.max(0)
    l,h,t,u=OPT['bounds']
    start=max(0,int(x+l*(r-x)))
    end=min(view['rgb'].shape[1],int(x+h*(r-x)))
    high=max(0,int(y+t*(b-y)))
    low=min(view['rgb'].shape[0],int(y+u*(b-y)))
    zone=np.zeros(view['rgb'].shape[:2],bool)
    zone[high:low,start:end]=True
    return zone,[start,high,end,low]


def audit(parent,trial,view,zone):
    from .feedback import load_rgb
    size=view['rgb'].shape[1::-1]
    a,b=(load_rgb(src,size) for src in [parent/'matched.png',trial])
    return escaped(a,b,zone)


def conditional(parent,failed,view):
    if (parent==failed or not (failed/'bristles.json').exists() or
            not (failed/'matched.png').exists()):
        return False
    if read(failed/'changes.json')['parent']!=parent.name:
        return False
    return audit(parent,failed/'matched.png',view,support(view)[0])['fault']


def proposal(parent,folder,cfg,view):
    """Rebuild the same selected cheek stubble only after detecting a distant streak. Verify the offsets and every guide against the geometry, then require a new full frame and independent sensor strip."""
    from . import bristles
    failed=WORK/'p151_stubble'
    result=read(failed/'widths/selection.json')
    if result['reference']['source']!=parent.name or not result['accepted']:
        raise ValueError('Unrelated optical evidence')
    info=bristles.materialize(parent,folder,cfg,result,failed/'widths')
    cfg['native']['fibre_guard']=dict(check=OPT)
    zone,rect=support(view)
    return dict(**info,failed_source=failed.name,previous_defect=audit(parent,failed/'matched.png',view,zone),
                previous_render=digest(failed/'matched.png'),check=OPT,rect=rect)


def compatible(a,b,first,second):
    keys=('resolution','operation','trials','common','box','border','seed','samples')
    return (first==second and first in ('CPU','GPU') and
             all(a[k]==b[k] for k in keys) and a['operation']=='support' and a['trials']==[None])


def paired(parent,folder,view,rect,inner,opt=OPT):
    from .optical_series import series
    from .feedback import load_rgb
    from .production_batches import on
    def expose(src,lab):
        path=series(src,lab,view,'support',{},[None],rect,opt['replay_seed'],opt['replay_samples'])
        return path,read(path/'plan.json'),read(path/'series.json')[0]
    def both(sub):
        return (expose(parent,folder/'cross_parent'/sub),expose(folder,folder/'cross_check'/sub))
    def matched(a,b):
        return (compatible(a[1],b[1],a[2]['device'],b[2]['device']) and
                a[2]['lens']==b[2]['lens'] and a[2]['position']==b[2]['position'])
    a,b=both('')
    if not matched(a,b):
        with on('CPU'):
            a,b=both('repeat')
    if not matched(a,b):
        raise ValueError('Unmatched local control pair')
    size=view['rgb'].shape[1::-1]
    images=[load_rgb(p[0]/'000.png',size) for p in (a,b)]
    measured=escaped(images[0],images[1],inner,opt)
    return dict(**measured,device=a[2]['device'],seed=a[1]['seed'],samples=a[1]['samples'],
                source=a[2]['sha'],proposal=b[2]['sha'])


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .bristles import criterion as primary
    view=selected()[0]
    zone,rect=support(view)
    ok,info=primary(parent,folder,before,after)
    audit1=audit(parent,folder/'matched.png',view,zone)
    margin=20
    x,y,r,b=rect
    inner=np.zeros_like(zone)
    inner[y+margin:b-margin,x+margin:r-margin]=True
    audit2=paired(parent,folder,view,rect,inner)
    return bool(ok and not audit1['fault'] and not audit2['fault']),dict(**info,
         direct=audit1,uncorrelated=audit2,curves=read(folder/'strand_check.json'))


def main():
    from .revision import search
    from .analyze_photos import selected
    parent=WORK/read(WORK/'bristles.json')['best']
    ok=conditional(parent,WORK/'p151_stubble',selected()[0])
    search('bristles','fibre_guard','p152_guarded',proposal,criterion,
           'front face bare_face left45 right45 left90 right90',
           '' if ok else 'No out-of-region anomaly on the cheek edit')


if __name__=='__main__':
    main()
