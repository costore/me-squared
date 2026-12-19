"""Choose a circular camera track from the posed crown, beard and actual neck boundary."""
import numpy as np
from .common import CP,ROOT,read,write,digest

OPT=read(ROOT/'configs/framing.json')


def neck(vertices,faces,cut):
    a=np.asarray(faces,int)
    edges=np.stack([a.ravel(),np.roll(a,1,axis=1).ravel()],-1)
    ids,n=np.unique(np.sort(edges,axis=1),axis=0,return_counts=True)
    points=vertices[np.unique(ids[n==1])]
    return points[points[:,1]<cut]


def shape(folder,opt=OPT):
    from .coverage import read_hair
    from scipy.spatial import ConvexHull
    from .face_model import SKIN_END
    base=np.load(CP/'04_surface/view0_level1.npz')
    v=base['v']+np.load(folder/'delta.npy')
    q=base['q'][:4*SKIN_END]
    def hull(p):
        xyz=p[:,[0,2,1]]*np.array([.001,-.001,.001])
        return xyz[ConvexHull(xyz).vertices]
    scalp,beard=[read_hair(folder,k)[0].reshape(-1,3) for k in ('scalp','beard')]
    crown=hull(np.vstack([v[v[:,1]>76],scalp[scalp[:,1]>76]]))
    chin=hull(np.vstack([v[(v[:,2]>opt['min_depth_mm'])&(v[:,1]<-43.)],beard[beard[:,1]<-46]]))
    cut=hull(neck(v,q,opt['neck_below_mm']))
    return dict(crown=crown,chin=chin,cut=cut)


def screen(xyz,config,count):
    tilt=np.deg2rad(config['elevation_deg'])
    r=config['radius_m']
    phi=np.arange(count)*np.pi*2./count
    arm=np.stack([np.sin(phi),-np.cos(phi),np.zeros_like(phi)],axis=1)
    h=np.stack([np.cos(phi),np.sin(phi),np.zeros_like(phi)],axis=1)
    axis=arm*np.cos(tilt)+[0.,0.,np.sin(tilt)]
    up=-arm*np.sin(tilt)+[0.,0.,np.cos(tilt)]
    d=xyz-np.asarray(config['target_m'])
    depth=r-axis@d.T
    if depth.min()<=.01:
        raise ValueError('Camera penetrates the head')
    extent=config['lens_mm']/(36.*depth)
    return np.stack([.5+(h@d.T)*extent/config['aspect'],.5-(up@d.T)*extent],axis=-1)


def span(points,target):
    xy=points[:,:2]-target[:2]
    rho=np.linalg.norm(xy,axis=1)
    return np.stack([rho,-rho]),points[:,2]-target[2]


def sweep_bounds(xyz,config):
    # At fixed height and radius, v=(az + b x)/(c - d x). Extremes occur
    # when the camera, the point and the rotation axis lie in one plane.
    x,z=span(xyz,config['target_m'])
    a=np.deg2rad(config['elevation_deg'])
    depth=config['radius_m']-x*np.cos(a)-z*np.sin(a)
    if depth.min()<=.01:
        raise ValueError('Camera penetrates the head')
    v=.5-(z*np.cos(a)-x*np.sin(a))*config['lens_mm']/(36.*depth)
    return v.min(0),v.max(0)


def inspect(cloud,config,frames,opt=OPT):
    results={}
    for name,points in cloud.items():
        lo,hi=sweep_bounds(points,config)
        xy=screen(points,config,frames)
        y=xy[:,:,1]
        if (np.any(y<lo-1.e-8) or np.any(y>hi+1.e-8) or
            xy[:,:,0].min()<0. or xy[:,:,0].max()>1.):
            raise ValueError('Orbit does not contain expected projection')
        results[name]=y
    top=results['crown'].min(1)
    data=dict(crown_min=top.min(),chin_max=results['chin'].max(),cut_min=results['cut'].min(),
           spread=np.ptp(top),frames=frames,
           extrema=[dict(hair=y,chin=a.max(),neck=b.min()) for y,a,b
                    in zip(top,results['chin'],results['cut'],strict=True)])
    data['valid']=bool(data['crown_min']>=opt['crown_margin']-1.e-7 and
                   data['chin_max']<=opt['chin_limit']+1.e-7 and
                   data['cut_min']>=1.+opt['edge_margin']-1.e-7)
    return data


def select(cloud,basic,opt=OPT):
    choices=[]
    for height in dict.fromkeys([basic['elevation_deg'],*opt['elevations']]):
        candidate=_at_angle(cloud,dict(basic,elevation_deg=height),opt)
        if candidate is not None:
            profile,score=candidate
            choices.append((score+.00135*abs(height-basic['elevation_deg']),profile))
    if not choices:
        raise ValueError('No feasible camera excludes the neck cut and frames the posed face')
    return min(choices,key=lambda x:x[0])[1]


def _at_angle(cloud,basic,opt=OPT):
    from scipy.spatial import ConvexHull
    target=np.array(basic['target_m'],float)
    target[2]=0.
    a=np.deg2rad(basic['elevation_deg'])
    c,s=np.cos(a),np.sin(a)
    radii=np.arange(*opt['radius'])
    heights=np.arange(*opt['heights'])
    k=heights[None,:,None]
    r=radii[:,None,None]
    def project(points):
        rho,z=span(points,target)
        xz=np.c_[rho.ravel(),np.tile(z,2)]
        if len(xz)>10:
            xz=xz[ConvexHull(xz).vertices]
        reach=xz[:,0]
        h=xz[:,1]-k
        return (h*c-reach*s)/(36.*(r-reach*c-h*s))
    hair=project(cloud['crown']).max(-1)
    jaw=-project(cloud['chin']).min(-1)
    boundary=-project(cloud['cut']).max(-1)
    nearest=np.maximum(opt['focal_mm'][0],(.5+opt['edge_margin'])/boundary)
    largest=np.minimum(np.minimum((.5-opt['crown_margin'])/hair,(opt['chin_limit']-.5)/jaw),
                       opt['focal_mm'][1])
    allowed=(nearest<=largest)&(boundary>.0001)&(hair>.0001)&(jaw>.0001)
    if not np.any(allowed):
        return None
    ideal=(.5-opt['preferred_margin'])/hair
    focal=np.clip(ideal,nearest,largest)
    score=abs(.5-focal*hair-opt['preferred_margin'])+.61*abs(.5+focal*jaw-opt['preferred_chin'])
    score+=.015*abs(np.log(focal/opt['nominal_lens_mm']))
    i,j=np.unravel_index(np.argmin(np.where(allowed,score,np.inf)),score.shape)
    target[2]=heights[j]
    return dict(basic,target_m=target.tolist(),radius_m=float(radii[i]),lens_mm=float(focal[i,j])),float(score[i,j])


def plan(source,folder,count,basic,opt=OPT):
    points=shape(source,opt)
    profile=select(points,basic,opt)
    check=inspect(points,profile,count,opt)
    if not check['valid']:
        raise ValueError('Orbit failed silhouette check')
    report=dict(model=source.name,source=digest(source/'delta.npy'),settings=opt,track=profile,
                check=check,extreme_points={k:len(v) for k,v in points.items()})
    write(folder/'framing.json',report)
    return report
