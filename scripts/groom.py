"""Estimate short hair, eyebrow, lash and stubble paths on the registered surface."""
import numpy as np
import cv2 as cv
from scipy.interpolate import PchipInterpolator
from .common import CP,CONFIG,write
from .analyze_photos import selected
from .generate_textures import load_level
from .face_model import triangulate
from .reconstruct_face import restore
from .raster import rasterize,sample,interpolate
from .regions import curve,smooth,blur,masks

GROOM=CP/'07_groom'
CFG=CONFIG['groom']


def unit(a):
    return a/np.maximum(1.e-9,np.linalg.norm(a,axis=-1,keepdims=True))


def scatter(v,n,tri,count,rng):
    a,b,c=v[tri[:,0]],v[tri[:,1]],v[tri[:,2]]
    area=np.linalg.norm(np.cross(b-a,c-a),axis=1)
    ids=rng.choice(len(tri),size=count,p=area/area.sum())
    uv=rng.uniform(size=(count,2))
    uv[uv.sum(1)>1]=1.-uv[uv.sum(1)>1]
    w=np.c_[uv,1.-uv.sum(1)][:,:,None]
    return (v[tri[ids]]*w).sum(1),unit((n[tri[ids]]*w).sum(1))


def strands(p,n,direction,length,radius,rng,points=5,bend=None,scatter_angle=.105,
            tip=.12,depth=.045):
    count=len(p)
    vector=unit(direction+rng.normal(size=(count,3))*scatter_angle)
    if bend is None:
        bend=np.zeros_like(p)
    bend=bend+rng.normal(size=(count,3))*.056
    t=np.linspace(0.,1.,points)[None,:,None]
    p0=p-n*depth
    s=t*vector[:,None,:]+(t**2-t)*bend[:,None,:]
    hair=p0[:,None,:]+length[:,None,None]*s
    rad=np.broadcast_to(radius,(count,))*rng.uniform(.78,1.21,count)
    radii=rad[:,None]*(1.-(1.-tip)*t[:,:,0]**1.6)
    return hair.astype('f'),radii.astype('f')


def save_group(label,items):
    pos=np.concatenate([i[0] for i in items])
    radii=np.concatenate([i[1] for i in items])
    if np.any(~np.isfinite(pos)) or np.any(radii<=0):
        raise ValueError(label)
    np.savez(GROOM/f'{label}.npz',positions=pos,radii=radii)
    return dict(count=len(pos),mean_length_mm=np.linalg.norm(pos[:,-1]-pos[:,0],axis=1).mean(),
                mean_radius_mm=radii[:,0].mean())


def scalp_line(view,cam,depth):
    ann=view['ann']
    pts=[]
    if 'hairline' in ann:
        for x,y in ann['hairline']:
            if depth[y,x]>5000:
                continue
            u,v,w=cam.unproject(np.array([x,y]),depth[y,x])
            angle=np.rad2deg(np.arctan2(u,w))
            if abs(angle)<63:
                pts.append([angle,v])
    if len(pts)<5:
        # Sample the segmentation transition on the upper half of the visible face.
        hair=(view['seg']==1).astype('uint8')
        b=np.where((hair[:-1]==1)&(view['seg'][1:]==3))
        for i,j in zip(b[0][::8],b[1][::8]):
            if depth[i,j]>5000:
                continue
            u,v,w=cam.unproject(np.array([j,i]),depth[i,j])
            if w>40 and v>55:
                pts.append([np.rad2deg(np.arctan2(u,w)),v])
    if len(pts)<5:
        pts=[[-55,72],[-38,96],[-22,108],[0,108],[22,108],[38,96],[55,72]]
    for sign in [-1.,1.]:
        pts.extend([[sign*k,y] for k,y in
                    [(64,39),(68,23),(71,21),(74,32),(80,38),(89,41),
                     (95,38),(103,19),(109,-3),(121,-24),(145,-36),(180,-41)]])
    x,y=np.array(sorted(pts)).T
    d=np.r_[True,np.diff(x)>.10]
    return PchipInterpolator(x[d],y[d])


def scalp(v,n,tri,line,rng):
    def margin(p):
        return p[:,1]-line(np.rad2deg(np.arctan2(p[:,0],p[:,2])))
    use=margin(v[tri].mean(1))>-12.
    p,nrm=scatter(v,n,tri[use],int(CFG['scalp']*2.5),rng)
    x,y,z=p.T
    delta=margin(p)
    phase=.52*np.sin(x*.63)+.25*np.cos(x*1.44)+.24*np.sin(x*2.41+y*.72)
    prob=smooth((delta+phase+3.5)/10.5)
    prob*=1.-.34*smooth((z-33.)/37.)*smooth((y-86)/26)
    prob*=1.-.15*smooth((-y-5)/42)
    ids=np.flatnonzero((rng.uniform(size=len(p))<prob)&(abs(x)<87))
    take=rng.choice(ids,size=min(len(ids),CFG['scalp']),replace=False)
    p=p[take];nrm=nrm[take]
    x,y,z=p.T
    # Short, clipped shafts. The tips near the forehead point back from
    # the hairline, changing to downward growth over the occiput.
    forward=smooth((z-34.)/38.)
    rise=-.85+1.87*forward
    natural=np.c_[-.37+.002*x+.12*np.sin(z*.12),rise,-.66+.14*np.cos(x*.12)]
    tangent=unit(natural-nrm*(nrm*natural).sum(1,keepdims=True))
    length=CFG['buzz_mm']*rng.uniform(.84,1.16,len(p))*(.83+.17*smooth((y+4.)/95))
    length*=.62+.38*smooth((margin(p)+1.5)/6.)
    growth=unit(nrm+tangent*(.49+.38*forward)[:,None])
    return strands(p,nrm,growth,length,.0395,rng,points=4,scatter_angle=.19,tip=.72)


def tangent_from_image(dx,dy,n,c):
    a=np.c_[dx,-dy,np.zeros_like(dx)]@c.r
    proj=a-n*(a*n).sum(1,keepdims=True)
    return unit(proj)


def brows(view,cam,depth,normals,rng):
    ann=view['ann']
    p=view['pts'][:,:2]
    controls=ann.get('brows',[p[[46,53,52,65,55]],p[[285,295,282,283,276]]])
    result=[]
    for j,arc in enumerate(controls):
        sign=2*j-1
        n=CFG['brow_per_side']
        half=ann['brow_widths'][j] if 'brow_widths' in ann else [view['row']['face_width_px']*.025]*len(arc)
        coords=curve(arc,500,False,extra=half)
        if j==0:
            coords=coords[::-1]
        ix=rng.choice(len(coords),size=n,p=coords[:,2]/coords[:,2].sum())
        u=ix/(len(coords)-1)
        tail=smooth((u-.60)/.37)
        inner=1-smooth((u-.02)/.30)
        a=coords[ix]
        vrel=rng.uniform(-.76,.96,n)
        pix=a[:,:2].copy()
        pix[:,1]+=(vrel+.22*(1.-tail))*a[:,2]
        p0=cam.unproject(pix,sample(depth,pix))
        nrm=unit(sample(normals,pix))
        dx=sign*(1.-.68*inner)
        dy=-.34-.87*inner+1.38*tail-.47*vrel+.11*rng.normal(size=n)
        tangent=tangent_from_image(dx,dy,nrm,cam)
        length=np.clip(rng.normal(5.,1.3,n),2.2,8.8)*(1.-.18*tail)
        bend=1.23*tangent_from_image(np.full(n,sign*.52),np.ones(n),nrm,cam)-.46*nrm
        ok=(p0[:,2]>24.)&(p0[:,2]<160.)
        result.append(strands(p0[ok],nrm[ok],(tangent+.096*nrm)[ok],length[ok],
                              .035,rng,points=7,bend=bend[ok],scatter_angle=.107))
    return result


def lashes(v,rng):
    groups=[]
    for j,base in enumerate([1507,3721]):
        sign=j*2-1
        for upper in [True,False]:
            count=CFG['lash_upper' if upper else 'lash_lower']
            ids=np.r_[base+25:base+40,base] if upper else np.arange(base+16,base,-1)
            t=(np.arange(count)+rng.uniform(size=count))/count
            p=curve(v[ids],count*6,False)[np.minimum(count*6-1,(t*count*6).astype(int))]
            p+=rng.normal(size=p.shape)*[.09,.10,.085]
            p[:,1]+=.28 if upper else -.31
            p[:,2]+=.025
            y=np.full(count,-.24 if upper else -.62)
            x=sign*(-.16+.74*t)
            tangent=unit(np.c_[x,y,np.ones_like(y)])
            bend=np.c_[x*.17,np.full(count,.83 if upper else .25),np.full(count,.15)]
            normal=np.zeros_like(p);normal[:,2]=1
            length=(1.1+np.sin(t**1.35*np.pi)*.96)*rng.uniform(.77,1.16,count)*(2.24 if upper else 1.43)
            groups.append(strands(p,normal,tangent,length,.031 if upper else .023,rng,
                                  points=7,bend=bend,scatter_angle=.088,depth=.23))
    return groups


def beard(view,camera,depth,normals,rng):
    # Use photo ridge contrast for individual roots. The broad support follows
    # landmarks and is constrained to the lower face, never the lips.
    rgb=view['rgb']
    p=view['pts']
    ms=masks(view)
    gray=cv.cvtColor(rgb,cv.COLOR_RGB2GRAY).astype('f')/255.
    ridges=np.clip((blur(gray,1.55)-gray)/(.084+gray),0,1)
    y,x=np.ogrid[:len(gray),:gray.shape[1]]
    px=view['row']['face_width_px']/710
    ax=abs(x-p[13,0])/px
    ay=(y-p[13,1])/px
    def region(u,w,v,h):
        return np.exp(-((ax-u)/w)**2-((ay-v)/h)**2)
    zone=(region(50,63,-86+.0032*ax**2,28)+.72*region(141,39,-56+.42*(ax-100),36)
          +.41*region(172,27,-8,48)+.75*region(7,39,76,17)+.16*region(5,48,135,45)
          +1.23*region(41,73,219-.001*ax*ax,15)+.11*region(116,92,203-.001*ax**2,32))
    zone*=smooth((y-p[2,1]+6*px)/(17*px))
    zone*=ms['skin']*(1.-ms['lip'])**3*(1.-ms['nostrils'])
    prob=zone**1.6*(.008+ridges**1.55)
    prob*=depth<5000
    if prob.sum()<1:
        return []
    count=round(CFG['beard']*min(1.,ridges[zone>.32].mean()/.045)) if (zone>.32).any() else 0
    if count<20:
        return []
    take=rng.choice(prob.size,count,replace=True,p=(prob/prob.sum()).ravel())
    py,pxx=np.divmod(take,gray.shape[1])
    xy=np.c_[pxx,py]+rng.uniform(-.7,.7,(count,2))
    p0=camera.unproject(xy,sample(depth,xy))
    n=unit(sample(normals,xy))
    # Structure tensor: the minor eigenvector follows an observed hair shaft.
    gx=cv.Sobel(gray,cv.CV_32F,1,0)
    gy=cv.Sobel(gray,cv.CV_32F,0,1)
    phi=.5*np.arctan2(sample(blur(2*gx*gy,1.5),xy),sample(blur(gx*gx-gy*gy,1.5),xy))+np.pi/2
    dx=np.cos(phi)*np.sign(np.sin(phi))
    dy=np.abs(np.sin(phi))
    side=np.sign(xy[:,0]-p[13,0])
    above=(py<p[13,1]+18*px)
    natural=side*np.where(above,.72,-.36)
    tangent=tangent_from_image(.58*dx+.42*natural,.58*dy+.42,n,camera)
    growth=unit(tangent+n*(.5+rng.uniform(-.18,.36,count))[:,None])
    length=np.clip(rng.lognormal(np.log(1.18),.4,count),.35,3.)
    length*=np.where(above,.94,1.065)
    ok=(p0[:,2]>60)&(p0[:,2]<139)
    return [strands(p0[ok],n[ok],growth[ok],length[ok],.042,rng,points=4,
                    bend=-.31*n[ok],scatter_angle=.17,tip=.32)]


def fuzz(v,n,tri,rng):
    p,nrm=scatter(v,n,tri,int(CFG['vellus']*4),rng)
    x,y,z=p.T
    ax=abs(x)
    allow=((z>33.)&(y>-90)&(y<82)&(ax>21)&(abs(y-33)>11))|((z>12)&(ax>61)&(y>-50)&(y<59))
    ok=np.flatnonzero(allow)[:CFG['vellus']]
    p=p[ok];nrm=nrm[ok]
    down=np.array([0.,-1.,-.15])
    tangent=unit(down-nrm*(nrm*down).sum(1,keepdims=True))
    length=rng.uniform(.24,1.25,len(ok))
    return strands(p,nrm,unit(tangent+nrm*.69),length,.010,rng,points=4,depth=.022,
                   scatter_angle=.29,tip=.17)


def main():
    rng=np.random.default_rng(CONFIG['seed'])
    fit,_,_=restore(CP/'03_relief')
    cam=fit.cameras[0]
    view=selected()[0]
    GROOM.mkdir(exist_ok=True)
    v,n,q,uv=load_level(0)
    tri=triangulate(q[:11144*16])
    depth,which,bary=rasterize(cam.project(v),tri,cam.depth(v),cam.w,cam.h,True)
    norm=interpolate(n,tri,which,bary)
    line=scalp_line(view,cam,depth)
    meta={'scalp':save_group('scalp',[scalp(v,n,tri,line,rng)]),
          'brows':save_group('brows',brows(view,cam,depth,norm,rng)),
          'lashes':save_group('lashes',lashes(v,rng)),
          'vellus':save_group('vellus',[fuzz(v,n,tri,rng)])}
    whiskers=beard(view,cam,depth,norm,rng)
    if whiskers:
        meta['beard']=save_group('beard',whiskers)
    print(meta,flush=True)
    write(GROOM/'groom.json',meta)


if __name__=='__main__':
    main()
