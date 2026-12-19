"""Separate photographed mesostructure from inferred, regionally oriented microrelief."""
import zipfile
import numpy as np
import cv2 as cv
from .common import CP,ROOT,MODELS,TEX,read,write,digest
from .bootstrap import fetch
from .generate_textures import noise3
from .regions import smooth,blur
from .surface_response import partition

OPT=read(ROOT/'configs/microrelief.json')


def spectrum(intensity):
    """Robust log-contrast in four spatial bands, from fine grain to folds."""
    data=np.log(np.maximum(.04,np.asarray(intensity,'f')))
    scales=[0.,.91,1.85,3.65,7.45]
    images=[blur(data,s) for s in scales]
    out=[]
    for lo,hi in zip(images,images[1:]):
        a=abs((lo-hi)[18:-18,18:-18])
        cap=np.percentile(a,99.)
        out.append(float(np.sqrt(np.mean(np.minimum(a,cap)**2))))
    return np.array(out)


def ablate(parent,folder,view):
    from .runtime import blender
    from .feedback import load_rgb
    target=folder/'bracket'
    if not (target/'complete.json').exists():
        blender('probe-grain','probe_grain',target,file=parent/'portrait.blend',log=folder/'probe.log')
    record=read(target/'complete.json')
    if record['source']!=dict(source=digest(parent/'portrait.blend'),settings=OPT['bracket']):
        raise ValueError('Ablation sequence does not correspond to this parent')
    x,y,r,b=OPT['bracket']['crop']
    crop=np.array([x/1280,y/1707,r/1280,b/1707])
    h,w=view['rgb'].shape[:2]
    x,y,r,b=np.rint(crop*[w,h,w,h]).astype(int)
    luminance=np.array([.28,.60,.12],'f')
    reference=view['rgb'][y:b,x:r].astype('f')@luminance/255
    rows=dict(reference=spectrum(reference))
    for key in record['order']:
        sample=load_rgb(target/(key+'.png'),(r-x,b-y))@luminance
        rows[key]=spectrum(sample)
        if key=='control':
            base=sample
        rows[key+'_change']=spectrum(np.maximum(.04,.50+(sample-base)))
    write(target/'band_energy.json',rows)
    return rows


def decode(path,sha):
    if digest(path)!=sha:
        raise ValueError('Microrelief checksum mismatch')
    with zipfile.ZipFile(path) as archive:
        fields=[]
        for field in OPT['tile']['fields']:
            payload=archive.read('fair-natural-pore-human-skin_'+field+'.png')
            a=cv.imdecode(np.frombuffer(payload,np.uint8),-1)
            if a.ndim!=2 or a.shape!=(2048,2048):
                raise ValueError('Expected a scalar 2048 tile')
            a=a.astype('f')
            # Subtract the local mean with periodic boundary conditions. Only
            # relative surface structure, never donor colour, is transferred.
            low=blur(cv.copyMakeBorder(a,64,64,64,64,cv.BORDER_WRAP),7.4)[64:-64,64:-64]
            band=a-low
            if field=='Height':
                # Suppress the sharp, polygonal synthetic borders. Deep
                # follicular depressions and their flanks remain.
                band=.73*blur(cv.copyMakeBorder(band,5,5,5,5,cv.BORDER_WRAP),.88)[5:-5,5:-5]+.27*band
            fields.append(np.clip(band/band.std(),-5.3,5.3))
        return np.stack(fields,axis=2)


def substrate():
    tile=OPT['tile']
    path=MODELS/'microrelief/livepbr.zip'
    path.parent.mkdir(exist_ok=True)
    fetch(path,tile['sha256'],tile['source'])
    return decode(path,tile['sha256'])


def wrap(source,uv):
    """Periodic bilinear samples, with no UV chart dependence or 32K OpenCV limit."""
    rows=len(uv)
    if rows==0:
        return np.empty((0,source.shape[2]),'f')
    width=min(1953,rows)
    shape=((rows+width-1)//width,width)
    coords=np.zeros((*shape,2),'f')
    coords.reshape(-1,2)[:rows]=(uv%1.)*np.array(source.shape[1::-1],'f')
    samples=cv.remap(source,coords,None,cv.INTER_LINEAR,borderMode=cv.BORDER_WRAP)
    return samples.reshape(-1,source.shape[2])[:rows]


def pattern(pos,lip,exterior,tile,opt):
    """Inferred only. Surface millimetres, not UV tile counts, set feature size."""
    x,y,z=pos.T
    tissue=partition(pos,lip)
    roi=np.clip(.33+.24*tissue['temple']+.47*tissue['forehead']+.77*tissue['cheeks']+
                1.11*tissue['nose']+.57*tissue['chin']+.14*tissue['lids'],.0,1.34)
    reach=exterior*(1.-lip)
    weight=roi*reach
    # Triplanar cylindrical transition. Local coordinates bend around
    # the temple, brow, mouth corner and under-eye fold. A small warp
    # decorrelates lines while maintaining locally continuous slopes.
    side=smooth((abs(x)-42.)/29.)*smooth((86.-z)/44.)
    cap=smooth((y-87.)/44.)
    planes=np.stack([(1.-side)*(1.-cap),side*(1.-cap),cap],axis=1)
    planes/=np.linalg.norm(planes,axis=1,keepdims=True)
    u=x+.19*noise3(pos,1.8,814)+.026*noise3(pos,.26,821)
    v=y+.19*noise3(pos,2.4,815)+.032*noise3(pos,.29,827)
    w=z+.20*noise3(pos,1.3,816)+.023*noise3(pos,.24,832)
    v+=1.74*np.exp(-((abs(x)-27.)/21.)**2-((y-23.)/16.)**2)
    v-=.00195*x*x*np.exp(-((y-65.)/28.)**2)
    u+=.14*abs(y+21.)*np.sign(x)*smooth((abs(x)-5.)/11.)*np.exp(-((y+19.)/33.)**2)
    size=opt['tile']['tile_mm']
    result=np.zeros((len(pos),3),'f')
    for i,(s,t) in enumerate(((u*.83,v*1.28),(v+.25*w+44.,w*.88),(u*.91-8.,w-18.))):
        active=planes[:,i]>.0002
        uv=np.column_stack([s[active],t[active]])/size
        result[active]+=wrap(tile,uv)*planes[active,i,None]
    amount=np.clip(1.+.39*noise3(pos,3.53,1004)+.266*noise3(pos,.89,807),.28,1.69)
    return result*(amount*weight)[:,None]


def tangent_normals(pos,h,valid):
    """Differentiate height in the local orthonormal tangent frame, in mm.

    Horizontal texels advance U. Downward texels *decrease* V. Reject
    discontinuous stencils on chart edges instead of extrapolating slopes.
    """
    length=lambda a:np.sqrt(np.einsum('...k,...k->...',a,a))
    n=np.zeros_like(pos,dtype='f')
    n[:,:,2]=1.
    for i in range(1,len(h)-1,157):
        j=min(i+157,len(h)-1)
        right=np.s_[i:j,2:]
        left=np.s_[i:j,:-2]
        top=np.s_[i-1:j-1,1:-1]
        bottom=np.s_[i+1:j+1,1:-1]
        dx,dy=pos[right]-pos[left],pos[top]-pos[bottom]
        a=length(dx)
        t=dx/np.maximum(a[:,:,None],1.e-5)
        b=np.sum(t*dy,axis=-1)
        c=length(dy-b[:,:,None]*t)
        mask=valid[right]&valid[left]&valid[top]&valid[bottom]&valid[i:j,1:-1]
        mask&=(a>.034)&(c>.034)&(a<.57)&(length(dy)<.57)
        du=(h[right]-h[left])/np.maximum(.018,a)
        dv=(h[top]-h[bottom]-b*du)/np.maximum(.018,c)
        radius=np.hypot(du,dv)
        damp=.33/np.maximum(radius,.33)
        out=n[i:j,1:-1]
        out[:,:,0]=-du*damp*mask
        out[:,:,1]=-dv*damp*mask
        out/=length(out)[:,:,None]
    return n


def tone_strength(target,control,compatible):
    """Amount of excess one-to-two-pixel contrast attributable to pigmentation."""
    if not compatible:
        return 0.
    return float(np.clip(1.3*(1.-target[1]/max(1.e-6,control[1])),0.,.26))


def synthesize(parent,folder,cfg,opt,spectral):
    from .feedback import load_rgb
    from .intrinsic import atlas_positions,exterior_mask,atlas_image
    from .generate_textures import pad,png,_gutter,load_level
    from .mesh_audit import match_seams
    from .regions import linear,srgb
    from .pigment import write_color
    cv.setNumThreads(7)
    tile=substrate()
    valid,pos=atlas_positions()
    ext=exterior_mask(valid)
    lip=cv.imread(str(TEX/'lip.png'),0)[valid].astype('f')/255.
    sample=np.empty_like(pos,dtype='f')
    tone=np.empty(len(pos),'f')
    lip_noise=np.empty(len(pos),'f')
    for start in range(0,len(pos),352111):
        i=np.s_[start:start+352111]
        sample[i]=pattern(pos[i],lip[i],ext[i],tile,opt)
        tissue=partition(pos[i],lip[i])
        tone[i]=ext[i]*(tissue['forehead']+.33*tissue['lids'])
        lip_noise[i]=noise3(pos[i]*[1.,.176,.4],.19,876)*lip[i]
    mat=cfg['material']
    # Keep the existing random field at a reduced level. A second
    # individual micro-normal is evaluated in the correct tangent space.
    height=sample[:,0]*opt['height_rms_um']*.001+lip_noise*.0122
    print('Micro height RMS',height.std(),flush=True)
    normals=tangent_normals(atlas_image(valid,pos),atlas_image(valid,height),valid)[valid]
    old=load_rgb(TEX/'micro_normal.png')[valid]*2.-1.
    normals[:,:2]+=old[:,:2]*.61
    normals/=np.maximum(.12,np.linalg.norm(normals,axis=1,keepdims=True))
    _,_,q,u=load_level(0,1)
    indices=_gutter(valid,24)
    print('Tangent normals built',flush=True)
    def emit(key,values,synchronize=True):
        image=pad(atlas_image(valid,values),valid,24,indices)
        if synchronize:
            image=match_seams(q,u,image,8.)
        path=folder/(key+'.png')
        png(path,image,16)
        return dict(map=path.relative_to(CP).as_posix(),sha=digest(path))
    # Tangent axes rotate between islands. Do not blend tangent RGB across
    # those boundaries. The 3D scalar height is independent of these axes.
    normal_file=emit('micro_normal',.5+.5*normals,False)
    mat['epidermis']['detail']=normal_file
    emit('micro_inferred',.5+height/.096)
    rough=cv.imread(str(parent/'roughness.png'),-1)[valid].astype('f')/65535
    emit('roughness',np.clip(rough+opt['roughness_rms']*sample[:,1],.165,.765))
    prior=load_rgb(CP/mat['epidermis']['map'])[valid]
    prior[:,1]=np.clip(prior[:,1]+sample[:,2]*opt['coat_rms'],.0,.175)
    prior[:,2]=np.clip(prior[:,2]+sample[:,1]*.022,.14,.39)
    mat['epidermis'].update(emit('film',prior))
    mat['pores']['distance_um']*=.79
    mat['pores']['fine_noise']=.47
    mat['micro']=opt['strength']
    # Rebalance only the measured excess contrast in the bright forehead.
    control=spectral['control']
    compatible=spectral['pigment'][1]<control[1]*.84
    gain=tone_strength(spectral['reference'],control,compatible)
    previous=load_rgb(parent/'albedo.png')
    local=np.log(np.maximum(.065,previous@np.array([.24,.63,.13],'f')))
    px=valid.shape[0]/4096
    mid=blur(local,.97*px)-blur(local,6.7*px)
    adjustment=-tone*gain*mid[valid]
    # Pores are weakly pigmented. Tones derive from the fitted face, not the tile.
    pigment=(np.clip(sample[:,0]+.18,-3.9,0.)+.236*ext)*.0135
    pigment+=sample[:,0]*.0037
    base=linear(previous[valid])
    change=adjustment[:,None]*2.14+pigment[:,None]*np.array([.86,1.,1.08],'f')
    revised=np.clip(base*np.exp(change),.001,.89)
    seams=write_color(folder,valid,revised)
    return dict(micro_tile=opt['tile'],height_rms_um=1000*height.std(),
          amplitude_quantiles_um=np.percentile(height*1000,[1,10,50,90,99]),
          dye_rms=change.std(),forehead_excess=gain,measured_albedo_contribution=compatible,
          signed_micro_mm_per_unit=.096,seams=seams,
          affected=ext.sum(),mean_change=np.mean(abs(srgb(base)-srgb(revised))))


def proposal(parent,folder,cfg,view):
    """Ablate individual skin layers and correct excess mid-band contrast. Infer only subpixel relief, oil-film variation and follicular pigmentation from CC0 tile channels."""
    spectral=ablate(parent,folder,view)
    stats=synthesize(parent,folder,cfg,OPT,spectral)
    cfg.update(quality=OPT['samples'])
    return dict(**stats,bracket=spectral,settings=OPT)


def criterion(parent,folder,before,after):
    from .feedback import load_rgb
    from .analyze_photos import selected
    data=read(folder/'changes.json')['updates']
    view=selected()[0]
    h,w=view['rgb'].shape[:2]
    x,y,r,b=np.rint(np.array(OPT['bracket']['crop'])*[w/1280,h/1707,w/1280,h/1707]).astype(int)
    def features(path):
        img=load_rgb(path/'matched.png',(w,h))
        return spectrum(img[y:b,x:r]@np.array([.28,.60,.12],'f'))
    target=np.array(data['bracket']['reference'])
    a,c=features(parent),features(folder)
    def distance(x):
        return np.average(abs(np.log(np.maximum(x,1.e-6)/np.maximum(target,1.e-6))),weights=[1.,2.,1.,.6])
    ok=(distance(c)<distance(a)+.038 and
            after['regions']['skin']['delta_e76']<before['regions']['skin']['delta_e76']+.15)
    return ok,dict(forehead_log_rms=dict(reference=target,earlier=a,actual=c),
                   relative_mismatch=[distance(a),distance(c)])
