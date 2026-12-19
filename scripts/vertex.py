"""Constrain the optical vertex distance while retaining measured frame silhouettes."""
import numpy as np
from scipy.spatial import cKDTree
from .common import ROOT,CP,read
from .regions import smooth,curve
from .generate_textures import load_level
from .reconstruct_face import restore
from .optical_fit import temple
from .face_model import triangulate
from .cast_light import estimate


def slide(cam,xyz,depth):
    ray=xyz-cam.origin
    return xyz-ray*(depth/ray[...,2:])


def ease_bar(raw,old,new):
    attach=np.argmin(np.linalg.norm(old-raw[0],axis=1))
    t=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(raw,axis=0),axis=1))]
    guide=np.clip(t/t[-1],0.,1.)
    return raw+(new[attach]-old[attach])*(1.-smooth(guide))[:,None]


def select_frame(samples,target,min_clearance):
    feasible=[r for r in samples if r['minimum']>min_clearance and min(r['gap'])>8.]
    if not feasible:
        raise ValueError('No feasible frame depth')
    return min(feasible,key=lambda r:np.mean((np.array(r['gap'])-target)**2))


def apex(spec):
    r=spec['iris']
    z=np.sqrt(spec['radius']**2-r**2)+7.91-np.sqrt(7.91**2-r**2)+.03
    return np.array(spec['center'])+np.array(spec['axis'])*z


def proposal(parent,folder,cfg,view):
    """Move both refracting lens shells and rims along measured rays. Keep the nose-pad contacts, corneal clearance and hooks."""
    opt=read(ROOT/'configs/optical.json')['vertex']
    camera=restore(CP/'03_relief')[0].cameras[0]
    eye_specs=read(CP/'06_features/fit.json')['eyes']
    apexes=np.stack([apex(s) for s in eye_specs])
    with np.load(parent/'optics.npz') as parts:
        data=dict(parts)
    v,_,q,_=load_level(0,1)
    v+=np.load(parent/'delta.npy')
    tri=triangulate(q[:11144*4])
    high=CP/cfg['material'].get('bake_dir','09_sculpt')
    surface=np.load(high/'portrait_sculpt.npy',mmap_mode='r')
    # Broad phase: test both shell interiors and the rims, keeping a safety band on the tessellated skin.
    tree=cKDTree(v)
    candidates=[]
    for shift in np.r_[0.,np.arange(opt['first'],opt['last']+.01,opt['step'])]:
        shell=slide(camera,data['shells'][:,1],shift)
        rim=slide(camera,data['rims'],shift)
        bridge=slide(camera,data['bridge'],shift)
        test=np.vstack((shell[:,::4].reshape(-1,3),rim.reshape(-1,3),bridge))
        clearance,_=tree.query(test,distance_upper_bound=12.,workers=4)
        gap=np.linalg.norm(shell.reshape(2,-1,3)-apexes[:,None],axis=2).min(1)
        candidates.append(dict(depth=shift,gap=gap,minimum=clearance.min()))
    best=select_frame(candidates,opt['target_mm'],opt['clearance_mm']+.24)
    z=best['depth']
    moved=slide(camera,data['rims'],z)
    for j in range(2):
        data['supports'][j]=ease_bar(data['supports'][j],data['rims'][j],moved[j])
    discrepancy=np.max(np.linalg.norm(camera.project(data['rims'])-camera.project(moved),axis=-1))
    for key in ['bridge','hinges','shells','rims']:
        data[key]=slide(camera,data[key],z)
    # Gauge is measured in image pixels. Correct for the changed perspective scale.
    data['radii']*=camera.depth(moved)/camera.depth(slide(camera,moved,-z))
    hooks=[]
    for j in range(2):
        arm,row=temple(data['hinges'][j,-1],j,v,tri)
        data['temples'][j]=arm
        hooks.append(row)
    np.savez(folder/'optics.npz',**data)
    high_tree=cKDTree(surface[(surface[:,1]>-4.)&(surface[:,1]<67.)&(surface[:,2]>78.)])
    pts=np.vstack((data['rims'].reshape(-1,3),data['shells'].reshape(-1,3),data['bridge']))
    clearance,_=high_tree.query(pts,distance_upper_bound=6.,workers=5)
    minimum=min(6.,clearance.min())
    if minimum<opt['clearance_mm']:
        raise ValueError('Insufficient clearance on final sculpt')
    lamps=estimate(folder,view) if view['ann'].get('cast_shadow_bands') else []
    cfg.update(quality=opt['samples'])
    return dict(pose_samples=candidates,best=best,minimum_sculpt_mm=minimum,reprojection_px=discrepancy,
                supports=hooks,parallax=lamps,settings=opt,
                note='The target vertex gap is a modelling prior. Depth along each sight line is ambiguous.')


def criterion(parent,folder,before,after):
    data=read(folder/'changes.json')['updates']
    a,b=data['pose_samples'][0],data['best']
    return (np.mean(b['gap'])<np.mean(a['gap']) and data['reprojection_px']<.001
         and data['minimum_sculpt_mm']>data['settings']['clearance_mm']),dict(
        cornea_distance_mm=[a['gap'],b['gap']],frame_reprojection=data['reprojection_px'])
