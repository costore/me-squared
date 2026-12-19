"""Detail transfer from registered sculpt to editable mesh after face refinement."""
import cv2 as cv
import numpy as np
from .common import CP,TEX,CONFIG,write,read
from .regions import smooth
from .correct_surface import lip_section,section_stats
from .generate_textures import pad,png,_gutter
from .bake import vertex_height,bake,recompute,bounded_detail,check_normals

HIGH=CP/'09_sculpt'
LEVEL=CONFIG['sculpt']['levels']
SIZE=CONFIG['textures']['size']


def contact_limit(pos):
    x,y,z=pos.T
    area=smooth((24.-abs(x))/3.)*smooth((z-94.)/6.)
    line=-26.95-.0055*(x*x)
    return 1.-.94*area*np.exp(-((y-line)/2.6)**2)


import math
from numba import njit
from .generate_textures import _hash,RAW,load_level
from .mesh_audit import topology


@njit(cache=True)
def cellular_pores(pos,spacing,seed):
    """Aperiodic pore pits in mm. Evaluate the field across UV seams in object space."""
    height=np.zeros(len(pos),np.float32)
    for index in range(len(pos)):
        x=pos[index,0]/spacing
        y=pos[index,1]/(1.12*spacing)
        z=pos[index,2]/spacing
        # A 3D jittered cell is active only near a skin surface.
        ix=math.floor(x);iy=math.floor(y);iz=math.floor(z)
        distance=2.
        jitter=.0
        for a in range(ix-1,ix+2):
            if abs(x-a-.5)>.93:
                continue
            for b in range(iy-1,iy+2):
                if abs(y-b-.5)>.93:
                    continue
                for c in range(iz-1,iz+2):
                    if abs(z-c-.5)>.93:
                        continue
                    dx=x-a-.5-.427*_hash(a,b,c,seed)
                    dy=y-b-.5-.427*_hash(a,b,c,seed+1)
                    dz=z-c-.5-.427*_hash(a,b,c,seed+2)
                    dsq=dx*dx+dy*dy+dz*dz
                    if dsq<distance:
                        distance=dsq
                        jitter=_hash(a,b,c,seed+3)
        r=math.sqrt(distance)/(1.+.22*jitter)
        height[index]=(.0034*math.exp(-((r-.264)/.095)**2)-
                       .021*math.exp(-(r/.161)**2))*(.90+.31*jitter)
    return height


def tissue_weights(pos):
    x,y,z=pos.T
    ax=abs(x)
    face=smooth((z-49.)/42.)*smooth((y+89.)/22.)
    orbital=np.exp(-((ax-32.)/20.)**2-((y-35.)/11.)**2)*face
    wings=np.exp(-((ax-13.)/12.)**2-((y-.5)/13.)**2)*face
    cheeks=np.exp(-((ax-38.)/18.)**2-((y-1.)/24.)**2)*face
    lips=smooth((23.-ax)/5.)*smooth((y+40.)/6.)*smooth((-18.-y)/5.)*smooth((z-93.)/9.)
    weight=np.clip((.71+.37*face+.33*wings+.30*cheeks-.32*orbital)*(1.-.79*lips),.16,1.76)
    photo_gain=np.clip(1.-.53*orbital-.37*wings+.16*lips,.38,1.18)
    return weight,photo_gain


def main(HIGH=HIGH):
    directory=HIGH/'baked'
    directory.mkdir(exist_ok=True,parents=True)
    inspection=read(HIGH/'inspection.json')
    basis=CP/'feedback'/inspection['source']
    low,_,q1,u=load_level(0,CONFIG['sculpt']['animation_levels'])
    low+=np.load(basis/'delta.npy')
    report=topology(low,q1)
    report['non_neighbor_intersections']=inspection['non_neighbor_intersections']
    if any(report[k] for k in ['loose_vertices','zero_area_faces','flipped_neighbors','nonmanifold_edges',
                                'non_neighbor_intersections']):
        write(HIGH/'topology.json',report)
        raise ValueError('Cage check failed '+str(report))
    with np.load(HIGH/'registered.npz') as data:
        v,n,q,uv=data['v'],data['n'],data['q'],data['uv']
    H=CONFIG['textures']['displacement_mm']
    def read_height(key):
        im=cv.imread(str(TEX/(key+'.png')),-1)
        if im.dtype!=np.uint16:
            raise ValueError('Need a signed 16-bit map')
        return (im.astype('f')/65535.-.5)*(2*H)
    observed=vertex_height(q,uv,read_height('relief_photo'))
    synthetic=vertex_height(q,uv,read_height('relief_procedural'))
    opt=CONFIG['textures']
    pore,photo_gain=tissue_weights(v)
    exterior=np.zeros(len(v),bool)
    exterior[q[:11144*4**LEVEL].ravel()]=True
    pits=cellular_pores(v,opt.get('cell_spacing_mm',.412),CONFIG['seed']+5)
    pits*=pore*opt.get('pit_gain',.79)*exterior
    protect=contact_limit(v)
    observed*=photo_gain*protect
    synthetic=(synthetic*.72+pits)*protect*exterior
    bake_displacements(HIGH,report,inspection,v,n,q,uv,observed,synthetic,H)


def bake_displacements(HIGH,report,inspection,v,n,q,uv,observed,synthetic,H):
    """Use identical geometry audits and low/high correspondence for every displaced variant."""
    directory=HIGH/'baked'
    directory.mkdir(exist_ok=True,parents=True)
    height=bounded_detail(v,n,q,observed+synthetic)
    sculpt=v+n*height[:,None]
    signed=np.sum((sculpt-v)*n,axis=1)
    before=recompute(v,q)
    after=recompute(sculpt,q)
    # Include confidence measures on actual displaced geometry.
    report.update(high_quads=len(q),high_vertices=len(v),triangle_reversals=check_normals(v,sculpt,q),
                  peak_mm=abs(signed).max(),rms_mm=np.sqrt(np.mean(signed**2)),
                  signed_min_mm=signed.min(),signed_max_mm=signed.max(),
                  photo_rms_mm=np.sqrt(np.mean(observed**2)),synthetic_rms_mm=np.sqrt(np.mean(synthetic**2)),
                  backfacing_normals=int((np.sum(before*after,axis=1)<0).sum()))
    print('Topology and registered relief',report,flush=True)
    profile=lip_section(sculpt,after,q,level=LEVEL,res=52)
    report['contact']=section_stats(profile)
    report['contact']['minimum_over_42mm']=float(profile['gap'][abs(profile['x'])<21.0].min())
    print('Lip audit',report['contact'],flush=True)
    if report['triangle_reversals'] or report['backfacing_normals'] or not np.isfinite(sculpt).all():
        write(HIGH/'topology.json',report)
        raise ValueError('The surface did not pass geometric quality checks')
    np.save(HIGH/'portrait_sculpt.npy',sculpt)
    np.savez(HIGH/'height_sources.npz',photo=observed,procedural=synthetic,actual=signed)
    normal,delta,ok=bake(v,before,after,q,uv,signed,SIZE)
    valid=np.load(RAW/'valid.npy')
    report.update(bake_coverage=float(ok[valid].mean()),delta_sha=inspection['delta_sha'],
                  convention='OpenGL tangent normal, 16-bit linear displacement, midpoint 0.5',
                  full_range_m=.002*H)
    dilate=_gutter(ok,24)
    normal[~ok]=[0,0,1]
    png(directory/'normal.png',.5+.5*pad(normal,ok,indices=dilate),16)
    png(directory/'displacement.png',.5+pad(delta,ok,indices=dilate)/(2*H),16)
    write(HIGH/'topology.json',report)
    if report['bake_coverage']<.997:
        raise ValueError('UV coverage too low')
    print('Final bake',report['bake_coverage'],flush=True)


if __name__=='__main__':
    import sys
    from pathlib import Path
    main(Path(sys.argv[1]) if len(sys.argv)>1 else HIGH)
