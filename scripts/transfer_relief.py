"""Re-bake a camera-ray shape correction and check the baked height provenance."""
import numpy as np
from .common import read,CP,ROOT,digest


def transfer(source,count,indices,uv):
    from .registered_variant import check_layout
    with np.load(source/'registered.npz') as before:
        check_layout(before['q'],indices,before['uv'],uv)
    with np.load(source/'height_sources.npz') as heights:
        result=[heights[key] for key in ('photo','procedural')]
    if any(a.shape!=(count,) or not np.isfinite(a).all() for a in result):
        raise ValueError('Unusable inherited height field')
    return result


def safe(report,key):
    tests=('loose_vertices','nonmanifold_edges','zero_area_faces','flipped_neighbors',
       'non_neighbor_intersections','backfacing_normals','triangle_reversals')
    return bool(report['delta_sha']==key and not any(report[k] for k in tests)
        and report['bake_coverage']>.997 and report['contact']['minimum_over_42mm']>.0
        and report['contact']['crossed_fraction']==0.)


def verify(old,new,delta):
    record=read(new/'topology.json')
    if not safe(record,digest(delta)):
        raise ValueError('Failed high resolution transfer or lip penetration')
    with np.load(new/'registered.npz') as after:
        original=transfer(old,record['high_vertices'],after['q'],after['uv'])
    with np.load(new/'height_sources.npz') as result:
        for key,value in zip(('photo','procedural'),original,strict=True):
            if not np.array_equal(result[key],value):
                raise ValueError('Shape adjustment changed the '+key+' height history')
    return dict(heights_exact=True,source=digest(old/'height_sources.npz'),
                rebaked=digest(new/'height_sources.npz'))


def deform(parent,folder,cfg,view,root):
    from .registered_variant import apply
    from .generate_textures import load_level
    from .anchor import Contact,seat
    from .lash_fit import revise
    from . import saddle
    from .portrait_depth import field,geometry
    previous=CP/cfg['material']['bake_dir']
    base=load_level(0,1)[0]
    with np.load(root/'field.npz') as data:
        target=data['target']
    summary=read(root/'result.json')
    registration=apply(parent,folder,cfg,base,target)
    current=CP/cfg['material']['bake_dir']
    verification=verify(previous,current,folder/'delta.npy')
    # Transport roots first, then check both tips and roots on the actual sculpt.
    surface=Contact.surface(current)
    cam=geometry(parent)[2]
    opt=read(ROOT/'configs/anchor.json')
    coef=np.asarray(summary['consensus']['change'])*summary['limits']['fraction']
    def adjust(key,p,r):
        center=p[:,0]
        shift=field(center,summary['options'])@coef
        ray=(center-cam.origin)/cam.depth(center)[:,None]
        attached=p+(shift[:,None]*ray)[:,None].astype('f')
        revised,info=seat(attached,surface,*opt[key],opt['repeat']+3)
        info['root_motion_mm']=np.max(abs(shift))
        if info['after']['unattached'] or info['after']['submerged_tips']:
            raise ValueError('New geometry leaves detached strands')
        return revised,r,info
    hair=revise(parent,folder,cfg,adjust)
    del surface
    # The previous screw positions must still meet the skin and the frames.
    optical=cfg.get('optical_scene',{}).get('detailed',{})
    fitted=saddle.proposal(parent,folder,cfg,view) if optical.get('saddle') else None
    return dict(registration=registration,height_provenance=verification,hair=hair,nose_rest=fitted)
