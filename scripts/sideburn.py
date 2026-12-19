"""Estimate a taper from observed follicle locations. The hidden profile remains a haircut prior."""
import numpy as np
import cv2 as cv
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import PchipInterpolator
from .regions import smooth,blur,linear,srgb
from .raster import sample
from .common import ROOT,CP,read,write


def population(points,sign,px):
    h,w=int(px*132),int(px*106)
    x,y,z=points.T
    weights=smooth((x*sign-35.)/18.)
    result=np.histogram2d(y,z,(h,w),range=((0.,132.),(0.,106.)),weights=weights)[0]
    return result.astype('f')*(px*px)


def hair_edge(points,sign):
    # Estimate the anterior edge of the dense field. Sparse vellus and isolated
    # extensions are insufficient to move the boundary onto the forehead.
    pixels=2.
    count=population(points,sign,pixels)
    pressure=cv.GaussianBlur(count,(0,0),1.61*pixels,sigmaY=2.12*pixels)
    center=np.percentile(pressure[:,16:92],67,axis=1)
    candidates=(pressure>.50*center[:,None])&(pressure>.4)
    rows=(np.arange(len(count))+.5)/pixels
    cols=(np.arange(count.shape[1])+.5)/pixels
    estimate=np.max(cols[None,:]*candidates,axis=1)
    ok=(rows>=30.)&(rows<106.)&(estimate>24.)
    if ok.sum()<24:
        raise ValueError('Insufficient support to estimate a lateral hair boundary')
    smoothed=gaussian_filter1d(estimate[ok],2.14*pixels)
    spline=PchipInterpolator(rows[ok],smoothed)
    return lambda height:spline(np.clip(height,rows[ok][0],rows[ok][-1]))


def shift(v,edge,opt,rng):
    """Move only the temple-side transition from a hard cut to variable follicle spacing."""
    x,y,z=v.T
    sign=np.sign(x)
    t=z-edge
    reach=opt['reach_mm']
    weight=smooth((reach-abs(t))/(reach*.7))*smooth((y-32.)/17.)*smooth((104.-y)/16.)*smooth((abs(x)-42.)/13.)
    broad=1.75*np.exp(-((y-58.)/12.7)**2)-1.34*np.exp(-((y-85.)/10.)**2)
    wave=(.527*np.sin(.47*y+.15*sign)+.44*np.sin(.924*y+.764*sign)+.23*np.sin(.17*y-.884*sign))
    drift=broad+wave*opt['breakup_mm']+.27*sign
    offset=weight*np.clip(drift+rng.normal(0.,opt['spread_mm'],len(t)),-7.65,7.65)
    thinning=weight*(.50+.49*smooth((t+offset+7.)/12.))
    gain=1.-opt['fade']*thinning*rng.uniform(.78,1.30,len(t))
    lean=weight*(.74+.22*np.sin(.24*y+.08*x)+rng.normal(0.,.132,len(x)))
    return offset,np.clip(gain,.33,1.),lean


def feather(image,current,desired,distance,px):
    """Blend across the surface in millimetres. Keep small chromatic variation, remove a material step."""
    img=np.ascontiguousarray(image,dtype='f')
    local=cv.bilateralFilter(img,max(3,2*int(round(1.34*px))+1),.029,max(.63,.86*px))
    wide=blur(local,4.52*px)
    a=blur(current,3.37*px)
    b=blur(desired,2.95*px)
    # The signed difference is from area-normalized root counts on the same surface.
    correction=np.clip(a-b,-.53,.53)[:,:,None]*np.array([.46,.355,.284],'f')
    soft=wide*np.exp(correction)+img-local
    mix=smooth((17.05-abs(distance))/9.78)[:,:,None]
    return img+(soft-img)*mix


def boundary_transform(points,radii,edges,contact,opt):
    from .anchor import seat
    from .groom import unit
    rng=np.random.default_rng(opt['seed'])
    origin=points[:,0]
    edge=np.where(origin[:,0]>0,edges[1](origin[:,1]),edges[-1](origin[:,1]))
    offset,gauge,lean=shift(origin,edge,opt,rng)
    ids=np.flatnonzero(abs(offset)>.0001)
    root=origin[ids].copy()
    root[:,2]+=offset[ids]
    # Keep new roots on the same anatomical side of the head. Iteration moves
    # purely in the lateral direction, not independently towards or across the ear.
    for _ in range(4):
        gap,norm=contact.distance(root)
        step=-np.clip((gap+.051)/np.clip(np.abs(norm[:,0]),.65,1.),-3.14,3.14)
        root[:,0]+=np.sign(root[:,0])*step
    gap,norm=contact.distance(root)
    bad=(abs(gap)>.096)|(abs(norm[:,0])<.54)
    root[bad]=origin[ids[bad]]
    lean[ids[bad]]=0.
    gauge[ids[bad]]=1.
    gap,norm=contact.distance(root)
    guides=points[ids]
    d=guides-guides[:,:1]
    length=np.linalg.norm(d[:,-1],axis=1)
    side=np.sign(root[:,0])
    target=np.column_stack([.13*side,-.89+.122*np.sin(root[:,1]*.437),-.274+.133*np.cos(root[:,1]*.394)])
    tangent=unit(target-norm*np.sum(norm*target,axis=1,keepdims=True))
    goal=unit(tangent+.63*norm)
    direction=unit(d[:,-1])
    amplitude=lean[ids,None]*opt['growth']
    tip=unit(direction+amplitude*(goal-direction))*length[:,None]
    t=np.linspace(0.,1.,guides.shape[1])[None,:,None]
    path=d+(tip-d[:,-1])[:,None,:]*t**1.24
    candidate=root[:,None,:]+path*(1.-opt['clip_tips']*lean[ids,None,None])
    updated=points.copy()
    updated[ids]=candidate
    p,record=seat(updated,contact,*read(ROOT/'configs/anchor.json')['scalp'],5)
    before=origin[ids]
    after=p[ids,0]
    record.update(moved=int((np.linalg.norm(before-after,axis=1)>.01).sum()),
        motion_mm=np.percentile(np.linalg.norm(before-after,axis=1),[1,10,50,90,99,100]),
        protected=int(bad.sum()),taper=np.percentile(gauge[ids],[5,50,95]))
    return p,radii*gauge[:,None].astype('f'),record


def atlas(points,colors,sign,px):
    from .generate_textures import ear_zone
    h,w=int(px*132),int(px*106)
    x,y,z=points.T
    xyz=points
    mask=smooth((sign*x-36.)/16.)*smooth((y-24.)/10.)*smooth((115.-y)/11.)*(1.-ear_zone(xyz))
    includes=(mask>.001)&(z>=.0)&(z<106.)
    r=np.floor(y[includes]*px).astype('i')
    c=np.floor(z[includes]*px).astype('i')
    index=r*w+c
    def accumulate(values):
        return np.bincount(index,weights=values,minlength=h*w).reshape(h,w).astype('f')
    total=accumulate(mask[includes])
    data=np.stack([accumulate((mask*col)[includes]) for col in colors.T],2)
    # Small-area normalised convolution fills only the sparse grid samples.
    field=data/np.maximum(.006,total[:,:,None])
    keep=smooth(total/.17)
    for length in [.46,1.38,3.81,10.14,20.41]:
        volume=blur(total,px*length)
        temp=blur(data,px*length)/np.maximum(.0001,volume[:,:,None])
        field+=(temp-field)*(1.-keep[:,:,None])
        keep=np.maximum(keep,smooth(volume/.107))
    return field,mask


def metrics(image,dist,px):
    y=np.arange(image.shape[0])[:,None]/px
    area=(y>47.)&(y<92.)&(abs(dist)<8.)
    luminance=srgb(image)@np.array([.21,.69,.10],'f')
    slope=cv.Sobel(blur(luminance,.68*px),cv.CV_32F,1,0,scale=px/8.)
    decrease=abs(slope[area])*255.
    return dict(gradient=np.percentile(decrease,[50,90,95,99,100]),
                step_p95=np.percentile(decrease,95),area=int(area.sum()))


def update_color(parent,folder,old,new,edges,opt):
    from .intrinsic import atlas_positions
    from .feedback import load_rgb
    from .generate_textures import png
    from .pigment import write_color
    valid,pos=atlas_positions()
    current=linear(load_rgb(parent/'albedo.png')[valid])
    px=opt['pixels_mm']
    results={}
    for sign,name in [(-1,'R'),(1,'L')]:
        prev=population(old,sign,px)
        revised=population(new,sign,px)
        local,mask=atlas(pos,current,sign,px)
        y,z=(np.indices(prev.shape,dtype='f')+.5)/px
        dist=z-edges[sign](y)
        level=np.percentile(blur(prev,px*2.57)[(abs(dist+9.)<6.)&(y>48.)&(y<93.)],64)
        density=lambda x:np.clip(blur(x,1.68*px)/max(level,.72),0.,1.33)
        change=feather(local,density(prev),density(revised),dist,px)-local
        gate=smooth((y-32.)/16.)*smooth((102.-y)/14.)*smooth((z-11.)/12.)*smooth((83.-z)/14.)
        step=change*(opt['opacity']*gate)[:,:,None]
        select=mask>.001
        coords=pos[select][:,[2,1]]*px-.5
        current[select]+=sample(step,coords)*mask[select,None]
        np.clip(current,.0001,.937,out=current)
        after,_=atlas(pos,current,sign,px)
        png(folder/('temple_'+name+'.png'),srgb(np.hstack([local,after]))[::-1,::-1])
        np.savez(folder/('taper_'+name+'.npz'),distance=dist,before=prev,after=revised)
        results[name]=dict(earlier=metrics(local,dist,px),now=metrics(after,dist,px),reference_density=level)
    seams=write_color(folder,valid,current)
    return dict(temples=results,seams=seams)


def proposal(parent,folder,cfg,view):
    """Move the temporal scalp boundary in millimetres and taper and re-seat the follicles. Replace the abrupt pigment step with a surface transition weighted by the local density."""
    from .anchor import Contact
    from .lash_fit import revise
    from .coverage import read_hair
    cv.setNumThreads(6)
    opt=read(ROOT/'configs/sideburn.json')
    geom=Contact.surface(CP/cfg['material']['bake_dir'])
    p=read_hair(parent,'scalp')[0][:,0]
    edges={k:hair_edge(p,k) for k in (-1,1)}
    def adjust(key,hair,gauge):
        if key!='scalp':
            return hair,gauge,None
        return boundary_transform(hair,gauge,edges,geom,opt)
    data=revise(parent,folder,cfg,adjust)
    diag=data['diagnostics']['scalp']['after']
    if diag['unattached'] or diag['submerged_tips']:
        raise ValueError('The regroomed scalp crosses the skin')
    with np.load(folder/'strands/scalp.npz') as new:
        result=update_color(parent,folder,p,new['positions'][:,0],edges,opt)
    result.update(groom=data,settings=opt,limits='Sideburn extent, taper and emergence are inferred from adjacent roots. No profile photography available.')
    cfg['quality']=opt['samples']
    return result


def criterion(parent,folder,before,after):
    data=read(folder/'changes.json')['updates']
    prior,current=[np.mean([item[label]['step_p95'] for item in data['temples'].values()])
                   for label in ['earlier','now']]
    color=[m['regions']['hair']['delta_e76'] for m in [before,after]]
    return current<.83*prior and color[1]<color[0]+1.1,dict(gradient_srgb_per_mm=[prior,current],
           frontal_hair_deltaE=color)


if __name__=='__main__':
    import sys
    from .surface_pass import search
    search(sys.modules[__name__],'oral','sideburn','p80_hairline','front left45 right45 left90 right90 bare_face')
