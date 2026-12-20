"""Local changes of an existing control cage without discarding its sculpted surface history."""
from .common import CP,CONFIG,read,write,digest
import numpy as np


def check_layout(old_q,new_q,old_uv,new_uv):
    # Parallel OpenSubdiv evaluation can sum float32 weights in a different
    # order. Keep identical face indices and a sub-0.002 texel UV tolerance
    # at 4096 resolution. Comparing in chunks also caps memory use.
    if not np.array_equal(old_q,new_q) or old_uv.shape!=new_uv.shape:
        raise ValueError('Surface indices or UV parameterization changed')
    limit=4*np.finfo(np.float32).eps
    peak=0.
    for start in range(0,len(old_uv),131072):
        take=slice(start,start+131072)
        d=np.max(abs(old_uv[take]-new_uv[take]))
        if not np.isfinite(d) or d>limit:
            raise ValueError('UV parameterization changed')
        peak=max(peak,float(d))
    return peak


def carry(original,vertices,photo,procedural,detail=None):
    n=len(original)
    if not len(vertices)==len(photo)==len(procedural)==n:
        raise ValueError('Relief data must follow the exact same Catmull-Clark order')
    movement=np.linalg.norm(vertices-original,axis=1)
    update=np.zeros_like(procedural) if detail is None else np.asarray(detail)
    if update.shape!=procedural.shape or not np.isfinite(update).all():
        raise ValueError('Invalid auxiliary height prior')
    return photo.copy(),procedural+update,dict(shifted=int((movement>.00001).sum()),
       maximum_change_mm=movement.max(),extra_sites=int((abs(update)>.00001).sum()),
       macro_rms_change_mm=np.sqrt(np.mean(movement**2)),added_rms_mm=np.sqrt(np.mean(update**2)))


def apply(parent,folder,cfg,rest,candidate,extra=None):
    """Re-evaluate topology and bake prior displacement on the resulting normals.

    Restricted to local changes away from ocular and oral attachments. The caller
    must reseat hair and check the local contacts on the newly displaced shape.
    """
    from .runtime import blender
    from .mesh_audit import topology
    from .generate_textures import load_level
    from .final_bake import bake_displacements
    from .bake import check_normals
    source=CP/cfg['material']['bake_dir']
    high=folder/'high'
    high.mkdir(parents=True,exist_ok=True)
    cage=load_level(0,1)[2]
    old_delta=np.load(parent/'delta.npy')
    previous=rest+old_delta
    mask=np.linalg.norm(candidate-previous,axis=1)>1.e-6
    delta=old_delta.copy()
    delta[mask]=candidate[mask]-rest[mask]
    candidate=(rest+delta).astype('f')
    if not np.isfinite(candidate).all() or check_normals(rest,candidate,cage) or check_normals(previous,candidate,cage):
        raise ValueError('Flipped local control cage')
    np.save(folder/'delta.npy',delta)
    sha=digest(folder/'delta.npy')
    parent_sculpt=source/'height_sources.npz'
    if read(source/'topology.json')['delta_sha']!=digest(parent/'delta.npy'):
        raise ValueError('Parent sculpt does not match the fitted polygon cage')
    spec=high/'inspection.json'
    geo=high/'registered.npz'
    if not (spec.exists() and read(spec)['delta_sha']==sha and geo.is_file()):
        blender('local-cage','sculpt_surface',folder,file=parent/'portrait.blend',log=folder/'cage.log')
    inspection=read(spec)
    if inspection['delta_sha']!=sha or inspection['non_neighbor_intersections']:
        raise ValueError('Unexpected contact on the edited mesh')
    report=high/'topology.json'
    if not report.is_file() or read(report)['delta_sha']!=sha:
        with np.load(geo) as data,np.load(source/'registered.npz') as old,np.load(parent_sculpt) as prior:
            v,n,q,uv=(data[k] for k in ['v','n','q','uv'])
            uv_error=check_layout(old['q'],q,old['uv'],uv)
            detail=extra(v,n,q,uv) if extra else None
            photo,art,change=carry(old['v'],v,prior['photo'],prior['procedural'],detail)
        change.update(max_uv_deviation=uv_error,inherited_sha=digest(parent_sculpt),source=source.relative_to(CP).as_posix(),
               cage_vertices_changed=int(mask.sum()))
        write(high/'inherited.json',change)
        stats=topology(candidate,cage)
        stats['non_neighbor_intersections']=inspection['non_neighbor_intersections']
        if any(stats[k] for k in ['loose_vertices','zero_area_faces','flipped_neighbors','nonmanifold_edges']):
            raise ValueError('Local cage topology audit failed')
        bake_displacements(high,stats,inspection,v,n,q,uv,photo,art,CONFIG['textures']['displacement_mm'])
    result=read(report)
    if (result['delta_sha']!=sha or result['non_neighbor_intersections'] or
         result['triangle_reversals'] or result['backfacing_normals'] or result['bake_coverage']<.997 or
         result['contact']['minimum_over_42mm']<0.):
        raise ValueError('Updated relief failed the registration audit')
    cfg['material'].update(bake_dir=high.relative_to(CP).as_posix(),rebaked=True)
    return dict(surface=result,change=read(high/'inherited.json'))
