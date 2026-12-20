"""Infer fine negative spaces in a beard or brow as constrained changes in shaft width."""
import numpy as np
import cv2 as cv
from scipy import sparse
from .common import CP,ROOT,read,write,digest
from .hair_density import footprint,block,solve_radii,calibrate
from .regions import blur,smooth
from .raster import sample


def response(lines,widths,visibility,shape,scale):
    t=np.linspace(0.,1.,widths.shape[1])
    root=footprint(lines,widths*(1.-t),visibility,shape,scale)
    tip=footprint(lines,widths*t,visibility,shape,scale)
    return sparse.hstack([root,tip],format='csr')


def target(current,source,px,color_share):
    """Fit high frequencies, allowing only a fraction of broad contrast to affect absorption."""
    delta=np.log((current+.04)/(source+.04))
    medium=blur(delta,2.51*px)
    wide=blur(delta,13.2*px)
    return delta-medium+.80*(medium-wide)+color_share*wide


def gauge(r,solution,visibility,max_radius):
    a,b=np.split(solution,2)
    t=np.linspace(0.,1.,r.shape[1])
    multiplier=a[:,None]*(1.-t)+b[:,None]*t
    adjusted=np.clip(multiplier*r,.00054,max_radius)
    return (r+visibility[:,None]*(adjusted-r)).astype('f')


def solve(lines,r,visibility,skin,current,src,area,px,opt,region):
    confidence=np.clip(visibility,0.,1.)
    absorption=np.maximum(.0,np.log((skin+.039)/(current+.039)))
    delta=target(current,src,px,opt[region]['color_share'])
    bands=[]
    scales=[]
    for span,importance in opt['scales']:
        design=response(lines,r,confidence,area.shape,span)
        prior=design.sum(axis=1).A1
        coverage=block(absorption,span)
        residual=block(delta,span)
        weight=block(area,span)
        k=calibrate(prior,coverage,weight)
        a=k*design
        base=k*prior
        # The fraction of light already occluded is taken from the Cycles
        # measurement. Attenuate rays hidden behind optically dense groups.
        weight=weight/np.sqrt(1.+np.maximum(0.,coverage-1.1)**2)
        aim=np.clip(base+residual,0.,base+.56)
        bands.append(dict(design=a,weight=weight,target=aim,alpha=importance))
        scales.append(dict(px=span,absorption=k))
    coefficients,stats=solve_radii(bands,np.ones(len(lines)*2),opt)
    limited=1.+opt['alpha']*(coefficients-1.)
    limited=np.clip(limited,opt[region]['min_width'],opt[region]['max_width'])
    stats.update(scales=scales,solutions=np.percentile(limited,[5,25,50,75,95]))
    return limited,stats


def refit(p,r,cam,z,pigment,src,current,skin,region,mask,px,opt):
    v,u=np.where(mask>.051)
    left,top=max(0,u.min()-45),max(0,v.min()-45)
    box=np.s_[top:v.max()+46,left:u.max()+46]
    xy=cam.project(p)
    depth=cam.depth(p)
    visible=smooth((sample(z,xy)-depth+.103)/.219)
    prior=sample(mask,xy)
    active=np.flatnonzero((visible*prior).max(axis=1)>.068)
    # Pale, independently measured hairs are exempted from a dark opacity fit.
    painted=smooth((.38-pigment)/.31)
    full=prior[active]*visible[active]*painted[active,None]
    width=r[active]*2.*cam.f/depth[active]
    solution,info=solve(xy[active]-[left,top],width,full,skin[box],current[box],src[box],
                         mask[box],px,opt,region)
    before=r[active].copy()
    after=gauge(before,solution,full.max(1),opt[region]['limit_mm'])
    revised=r.copy()
    revised[active]=after
    info.update(adjusted=len(active),width_before_mm=before[:,0].mean(),width_after_mm=after[:,0].mean(),
             gain=after.sum()/before.sum())
    return revised,info


def measured(parent,folder,view,key):
    from .whisker import signals
    from .runtime import blender
    from .feedback import WORK
    dest=folder/('clear_'+key+'.png')
    previous=WORK/('p67_eyebrow' if key=='brows' else 'p68_whiskers')
    # Regions can only reuse an earlier control if it came from the same parent Blender file.
    if not dest.exists():
        early=previous/'changes.json'
        if early.is_file() and read(early)['parent']==parent.name:
            import shutil
            shutil.copyfile(previous/'isolated.png',dest)
        else:
            blender(key+' isolation','probe_fibres',dest,key,file=parent/'portrait.blend',log=folder/(key+'.log'))
    return signals(view,parent,dest)


def refine(parent,folder,cfg,view,key):
    from .lash_fit import revise
    from .hair_density import geometry
    from .filament_fit import decision_mask
    from .whisker import face_grid
    cv.setNumThreads(6)
    opt=read(ROOT/'configs/windows.json')
    cam,z,_=geometry(parent)
    m=decision_mask(view,key)
    px=face_grid(view)[0]
    src,current,skin=measured(parent,folder,view,key)
    settings=cfg['optical_scene']
    def change(system,p,r):
        if system!=key:
            return p,r,None
        pigment=np.zeros(len(p))
        if key in settings.get('filament',{}):
            pigment=np.load(CP/settings['filament'][key]['file'])
        elif key=='beard' and settings.get('shaft'):
            pigment=np.load(CP/settings['shaft']['path'])
        gauge,info=refit(p,r,cam,z,pigment,src,current,skin,key,m,px,opt)
        cfg['groom']['specular'][key]=opt[key]['specular']
        return p,gauge,info
    data=revise(parent,folder,cfg,change)
    cfg['quality']=opt['samples']
    return dict(**data,options=opt,region=key)


def brows(parent,folder,cfg,view):
    """Restore visible spaces between existing eyebrows by a constrained radiometric fit. Keep the 3D positions, roots and directions unchanged."""
    return refine(parent,folder,cfg,view,'brows')


def beard(parent,folder,cfg,view):
    """Test a width-only beard correction against the separated bright fibres. Exclude pale whiskers from the extinction estimate."""
    return refine(parent,folder,cfg,view,'beard')


def criterion(parent,folder,before,after):
    from .filament_fit import compare,decision_mask
    from .whisker import face_grid,signals
    from .complexion import consistency
    from .analyze_photos import selected
    key=read(folder/'changes.json')['updates']['region']
    view=selected()[0]
    px=face_grid(view)[0]
    m=decision_mask(view,key)>.58
    src,prev,_=signals(view,parent,folder/('clear_'+key+'.png'))
    _,new,_=signals(view,folder,folder/('clear_'+key+'.png'))
    data=consistency(parent,folder,before,after,[key])
    details=[compare(src,item,m,px) for item in (prev,new)]
    scores=np.array([z['cost'] for z in details])+1.46*data['regional'][:,0]
    return scores[1]<scores[0],dict(cost=scores,measured=details,**data)


def main():
    from .feedback import WORK
    from .polish import trial
    source=WORK/read(WORK/'cropped.json')['best']
    parent=trial(source,'p70_intervals',brows,criterion,views='bare_face eye front'.split())
    parent=trial(parent,'p71_gaps',beard,criterion,views='front skin left45'.split())
    write(WORK/'windows.json',dict(initial=source.name,best=parent.name))


if __name__=='__main__':
    main()
