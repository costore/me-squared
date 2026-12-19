"""Local skin relief from calibrated image directions and oriented reconstructions of four molds.

External data from A. Haro, B. Guenter and I. Essa, Eurographics Workshop on
Rendering 2001. See licenses/Haro-Guenter-Essa.txt for the full citation.
"""
import hashlib,os,subprocess,zipfile
import numpy as np
import cv2 as cv
from numba import njit,prange
from .common import CP,MODELS,ROOT,TEX,read,write,digest

OPT=read(ROOT/'configs/mold.json')


def patches(opt=OPT):
    target=MODELS/'microrelief/haro-normalmaps.zip'
    if not target.exists() or digest(target)!=opt['archive_sha256']:
        if os.getenv('PORTRAIT_OFFLINE')=='1':
            raise FileNotFoundError('Missing Haro normal data in offline mode')
        target.parent.mkdir(parents=True,exist_ok=True)
        # The historical author site only serves HTTP. Restrict the response to
        # one pinned, size-limited, non-executable archive. Do not follow redirects.
        tmp=target.with_suffix('.pending')
        subprocess.run(['curl','-q','--proto','=http','--max-filesize','1048576','--retry','2',
                        '--max-time','68','-fsS','-o',str(tmp),opt['source']],check=True)
        if digest(tmp)!=opt['archive_sha256']:
            raise ValueError('Mold archive digest mismatch')
        tmp.replace(target)
    result=[]
    with zipfile.ZipFile(target) as f:
        for spec in opt['patches']:
            info=f.getinfo(spec['name'])
            if info.file_size>300000:
                raise ValueError('Invalid map geometry')
            buf=f.read(spec['name'])
            if hashlib.sha256(buf).hexdigest()!=spec['sha256']:
                raise ValueError('Normal patch digest mismatch')
            image=cv.imdecode(np.frombuffer(buf,np.uint8),cv.IMREAD_COLOR)
            n=image[:,:,::-1].astype('d')/127.5-1.
            result.append((spec,n))
    return result


def integrate(n,pitch,cutoff,attenuation):
    """Band-limited least-squares projection of measured slopes onto an integrable field.

    Compare both V conventions. Reflect across the boundaries and reverse
    the normal component transverse to the seam for Neumann integration.
    """
    gx,gy=(-n[:,:,:2]/np.maximum(.49,n[:,:,2:])).transpose(2,0,1)
    dx=gx-np.median(gx)
    dy=gy-np.median(gy)
    h,w=gx.shape
    padded_x=np.hstack((dx,-dx[:,::-1]))
    padded_y=np.hstack((dy,dy[:,::-1]))
    px=np.fft.fft2(np.vstack((padded_x,padded_x[::-1])))
    py=np.fft.fft2(np.vstack((padded_y,-padded_y[::-1])))
    u=2.*np.pi*np.fft.fftfreq(2*w,pitch)[None,:]
    v=2.*np.pi*np.fft.fftfreq(2*h,pitch)[:,None]
    q=u*u+v*v
    band=(1.-np.exp(-q*cutoff**2*.5))*np.exp(-q*attenuation**2*.5)
    denominator=np.maximum(1.e-12,np.sum(band**2*(abs(px)**2+abs(py)**2)))
    def test(sign):
        z=-1j*(u*px+sign*v*py)/np.maximum(q,1.e-8)*band
        return (np.sum(q*abs(z)**2)/denominator,sign,z)
    energy,sign,sol=max((test(-1),test(1)),key=lambda record:record[0])
    z=np.fft.ifft2(sol).real[:h,:w]
    return z,dict(coherence=energy,v_sign=sign,pitch_mm=pitch,rms_mm=z.std(),
                  p01_p99_mm=np.percentile(z,[1.,99.]))


def fields(tiles,opt=OPT):
    data=[];details=[]
    h=min(v.shape[0] for _,v in tiles)
    w=min(v.shape[1] for _,v in tiles)
    for spec,n in tiles:
        z,stats=integrate(n,spec['pitch'],opt['highpass_mm'],opt['lowpass_mm'])
        z=np.clip(z,-4.2*z.std(),4.2*z.std())
        y,x=(np.array(z.shape)-[h,w])//2
        z=z[y:y+h,x:x+w]*spec['gain']
        gy,gx=np.gradient(z,spec['pitch'])
        val,basis=np.linalg.eigh(np.cov(np.stack([gx.ravel(),gy.ravel()])))
        theta=np.arctan2(-basis[1,-1],basis[0,-1])
        data.append(z)
        details.append(dict(**stats,name=spec['name'],axis=theta,slope_rms=np.sqrt(val.sum()),
                     anisotropy=val[1]/val[0],effective_rms_mm=z.std()))
    return np.stack(data).astype('f'),details


def orient(n,a):
    """Right-handed tangent basis. A second reference handles the poles."""
    up=np.broadcast_to([0.,1.,0.],n.shape).copy()
    up[abs(n[:,1])>.983]=[0.,0.,1.]
    u=np.cross(up,n)
    u/=np.maximum(1.e-10,np.linalg.norm(u,axis=1,keepdims=True))
    v=np.cross(n,u)
    c,s=np.cos(a)[:,None],np.sin(a)[:,None]
    return u*c+v*s,v*c-u*s


@njit(cache=True,parallel=True)
def synthesize(points,origin,step,axes,source):
    """Continuous overlap-add on a physical 3D grid independent of UV cuts."""
    result=np.zeros(len(points),np.float32)
    h,w=source.shape[1:]
    for i in prange(len(points)):
        x=(points[i,0]-origin[0])/step
        y=(points[i,1]-origin[1])/step
        z=(points[i,2]-origin[2])/step
        k,l,m=int(x),int(y),int(z)
        total=0.
        amp=0.
        for dx in range(2):
            for dy in range(2):
                for dz in range(2):
                    a=x-(k+dx)
                    b=y-(l+dy)
                    c=z-(m+dz)
                    row=axes[k+dx,l+dy,m+dz]
                    if row[9]==0.:
                        continue
                    sx=1.-abs(a)
                    sy=1.-abs(b)
                    sz=1.-abs(c)
                    f=sx*sx*(3.-2.*sx)*sy*sy*(3.-2.*sy)*sz*sz*(3.-2.*sz)
                    u=step*(a*row[0]+b*row[1]+c*row[2])+row[6]
                    v=step*(a*row[3]+b*row[4]+c*row[5])+row[7]
                    ix,iy=int(u),int(v)
                    if ix<0 or ix>=w-1 or iy<0 or iy>=h-1:
                        continue
                    t=u-ix
                    s=v-iy
                    source_id=int(row[8])
                    value=((1.-s)*((1.-t)*source[source_id,iy,ix]+t*source[source_id,iy,ix+1])
                          +s*((1.-t)*source[source_id,iy+1,ix]+t*source[source_id,iy+1,ix+1]))
                    total+=value*f*row[9]
                    amp+=f*f
        result[i]=total/np.sqrt(max(amp,1.e-9))
    return result


def direction(y,scale=1.):
    """Two doubled-angle structure tensor components, conditioned on contrast."""
    from .regions import blur
    f=np.log(.079+np.clip(y.astype('f'),0.,1.))
    band=blur(f,.85*scale)-blur(f,3.87*scale)
    x=cv.Sobel(band,-1,1,0)*(.125*scale)
    y=cv.Sobel(band,-1,0,1)*(-.125*scale)
    tensor=blur(np.stack((x*x-y*y,2.*x*y,x*x+y*y),2),6.85*scale)
    return tensor[:,:,:2]/(.000043+tensor[:,:,2:3])


def lattice(positions,normals,gradient,stats,shape,opt):
    """Assign overlapping skin patches in local tangent frames at spatial grid nodes."""
    from scipy.spatial import cKDTree
    from .surface_response import partition
    from .regions import smooth
    step=opt['patch_step_mm']
    origin=np.floor(positions.min(0)/step)*step-2.*step
    shape3=np.ceil((positions.max(0)-origin)/step).astype(int)+3
    result=np.zeros((*shape3,10),'f')
    tree=cKDTree(positions)
    # Probe the 3D lattice in strips to avoid a second full XYZ volume.
    loc=[];ids=[]
    for start in range(0,shape3[0],7):
        points=np.mgrid[start:min(shape3[0],start+7),:shape3[1],:shape3[2]].reshape(3,-1).T
        _,index=tree.query(points*step+origin,workers=5,distance_upper_bound=3.25*step)
        select=index<len(positions)
        loc.append(points[select]);ids.append(index[select])
    loc=np.vstack(loc)
    index=np.concatenate(ids)
    pos=positions[index]
    normals=np.asarray(normals[index],'d')
    normals=normals/np.maximum(1.e-8,np.linalg.norm(normals,axis=1,keepdims=True))
    data=partition(pos,np.zeros(len(pos),'f'))
    rng=np.random.default_rng(opt['seed'])
    # Four disjoint probabilities use anatomical position instead of the UV island.
    x,y,z=pos.T
    forehead=data['forehead']
    nasal=data['nose']
    neck=smooth((27.-z)/9.)*smooth((0.-y)/30.)
    middle=smooth((53.-abs(x))/32.)
    picks=np.stack((1.-forehead-nasal,forehead*middle,forehead*(1.-middle),nasal),1)
    code=(np.cumsum(picks,axis=1)<rng.random((len(x),1))).sum(1).clip(0,3)
    slope=np.array([d['axis'] for d in stats])[code]
    # Guide the patch using the photograph's dominant gradient. In regions
    # without observations the orientation comes only from the tissue model.
    g=gradient[index]
    amount=np.clip(np.linalg.norm(g,axis=1)*1.58,0.,1.)*opt['structure_weights']
    angle=.5*np.arctan2(g[:,1],g[:,0])
    prior=(forehead*1.57+data['cheeks']*np.sign(x)*.478+data['chin']*.21+
          data['lids']*(np.sign(x)*.29+1.57)+.33*(1.-middle)+.035*neck)
    # The angle of a line is defined modulo pi.
    diff=.5*np.arctan2(np.sin(2.*(angle-prior)),np.cos(2.*(angle-prior)))
    phase=prior+diff*amount-slope+rng.normal(0.,opt['rotation_std'],len(pos))+np.pi*rng.integers(2,size=len(pos))
    axis,east=orient(normals,phase)
    pitch=np.array([d['pitch_mm'] for d in stats])[code]
    rates=np.clip(1.+rng.normal(0.,opt['frequency_variation'],(len(pos),2)),.78,1.17)/pitch[:,None]
    extent=np.array([shape[2],shape[1]])
    vectors=np.stack([axis,-east],axis=1)*rates[:,:,None]
    limit=np.sum(abs(vectors),axis=2)*step
    shrink=np.minimum(1.,(.48*extent-2.)/np.maximum(.01,limit))
    vectors*=shrink[:,:,None]
    margin=limit*shrink+1.
    centers=rng.uniform(margin,extent-1.-margin)
    gain=np.clip(1.+rng.normal(0.,opt['amplitude_sigma'],len(pos)),.55,1.46)
    result[tuple(loc.T)]=np.column_stack([vectors.reshape(-1,6),centers,code,gain])
    return origin.astype('f'),result,len(loc)


def influence(p,lip,exterior):
    from .surface_response import partition
    from .regions import smooth
    areas=partition(p,lip)
    x,y,z=p.T
    fallback=.487+.11*smooth((z-32.)/28.)
    gain=fallback+.43*areas['cheeks']+.302*areas['forehead']+.751*areas['nose']
    gain+=.26*areas['temple']+.36*areas['chin']+.05*areas['lids']
    gain*=.73+.27*smooth((112.-y)/29.)
    return gain*(1.-smooth(lip/.85))*np.asarray(exterior,dtype='f')


def combine(n,old,gain,strength):
    raw=n[:,:2]/np.maximum(.51,n[:,2:])
    previous=old[:,:2]/np.maximum(.55,old[:,2:])
    w=np.minimum(1.,gain[:,None]*1.59)
    slope=strength*w*raw+previous*(1.-.765*w)
    norm=np.linalg.norm(slope,axis=1,keepdims=True)
    slope*=np.minimum(1.,.51/np.maximum(norm,.0001))
    v=np.column_stack([slope,np.ones(len(n),'f')])
    return v/np.linalg.norm(v,axis=1,keepdims=True)


def generate(parent,folder,view,cfg,opt=OPT):
    """Transfer signed heights at face scale and recover gradients in each UV chart's tangent frame."""
    from .camera import Camera
    from .feedback import load_rgb
    from .intrinsic import surface_support
    from .build_data import maps_for_surface
    from .generate_textures import _gutter,pad,png
    from .microrelief import tangent_normals
    from .raster import sample
    from .regions import masks,inflate,blur,smooth
    from .reflectance import protected
    from .transport import LUMA
    from .surface_response import partition
    import numba
    numba.set_num_threads(min(7,numba.get_num_threads()))
    cv.setNumThreads(6)
    bank,info=fields(patches(opt),opt)
    position,valid,outer,v,n=maps_for_surface(parent)
    cam=Camera.from_dict(read(CP/'03_relief/fit.json')['cameras'][0])
    image=view['rgb'].astype('f')/255.
    px=view['row']['face_width_px']/710.
    screen=cam.project(v)
    m=masks(view)
    artificial=np.maximum.reduce([m[k] for k in ('eyes','frame','brow','nostrils','scalp')])
    visible=(1.-blur(inflate(artificial,3.7*px),2.57*px))*(1.-protected(view))
    coverage=surface_support(v)*smooth((n[:,2]-.38)/.44)*sample(visible,screen)
    gradient=sample(direction(image@LUMA,px),screen)*coverage[:,None]
    root,axes,count=lattice(v,n,gradient,info,bank.shape,opt)
    print('Skin frames',count,'grid',axes.shape,'UV samples',int(valid.sum()),flush=True)
    p=position[valid]
    lip=cv.imread(str(TEX/'lip.png'),0)[valid].astype('f')/255.
    influence_map=np.empty(len(p),'f')
    for i in range(0,len(p),318949):
        cap=np.s_[i:i+318949]
        influence_map[cap]=influence(p[cap],lip[cap],outer[cap])
    active=influence_map>.001
    mm=np.zeros(len(p),'f')
    query=p[active]
    if not np.all(((query-root)/opt['patch_step_mm']>=0)&
              ((query-root)/opt['patch_step_mm']<np.array(axes.shape[:3])-1.)):
        raise ValueError('Invalid surface bounds')
    mm[active]=synthesize(query,root,opt['patch_step_mm'],axes,bank)*influence_map[active]
    del query,axes
    z=np.zeros(valid.shape,'f')
    z[valid]=mm
    normal=tangent_normals(position,z,valid)[valid]
    del position
    print('Height micrometres',np.percentile(mm[active],[.05,10.,50.,90.,99.95])*1000.,flush=True)
    detail=cfg['material']['epidermis']['detail']
    old=load_rgb(CP/detail['map'])[valid]*2.-1.
    mixed=np.empty_like(normal)
    for i in range(0,len(p),319477):
        cap=np.s_[i:i+319477]
        mixed[cap]=combine(normal[cap],old[cap],influence_map[cap],opt['base_gain'])
    note={}
    sparse=np.s_[::13]
    for key,region in partition(p[sparse],lip[sparse]).items():
        use=(region>.7)&active[sparse]
        if not use.any():
            continue
        amplitudes=np.linalg.norm(mixed[sparse][use,:2],axis=1)
        note[key]=dict(samples=int(use.sum()),height_rms_um=float(1000.*mm[sparse][use].std()),
                 slope_quantiles=np.percentile(amplitudes,[50.,90.,99.]))
    del active,p,old,mm,normal
    pixels=np.zeros((*valid.shape,3),'f')
    pixels[valid]=mixed*.5+.5
    del mixed
    idx=_gutter(valid,24)
    texture=folder/'micro_normal.png'
    png(texture,pad(pixels,valid,24,idx),16)
    del pixels
    png(folder/'inferred_height.png',pad(np.clip(.5+z/.148,0.,1.),valid,24,idx),16)
    profile=dict(maps=info,patches=count,controlled_vertices=int((coverage>.38).sum()),
        region_stats=note,asset=digest(texture),surface=digest(parent/'delta.npy'),
        normal_base=detail['sha'],controls=opt,height_range_mm=.148,
        report='External normal measurements were high-pass integrated, aligned in tangent frames and resynthesized. Pitch and strength are estimated. No external color was imported.')
    write(folder/'micro_detail.json',profile)
    return profile
