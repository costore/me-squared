"""Fit narrow light sources to the reflected paths through the two measured glasses."""
import numpy as np
from .common import CP,ROOT,read,write,digest
WORK=CP/'feedback'
OPT=read(ROOT/'configs/ocular-strips.json')


def active(xy,w):
    x,y=np.asarray(xy).T.astype(int)
    good=(x>=0)&(y>=0)&(y<w.shape[0])&(x<w.shape[1])
    good[good]=w[y[good],x[good]]>0.
    return good


def reserve(x,y,px):
    block=max(2,round(3.2*px))
    held=((x//block+2*(y//block))%5)==2
    return ~held,held


def rating(photo,img,w,px):
    """Tone, isolated bright lines, and their spatial support in the weighted region."""
    import cv2
    w=np.clip(np.asarray(w,float),0.,None)
    if w.sum()<2.:
        raise ValueError('No iris support')
    def tone(u):
        def response(a,b):
            def low(z):
                return cv2.GaussianBlur(z,(0,0),a*px,sigmaY=b*px)
            return low(u*w)/np.maximum(1.e-9,low(w))
        slow=response(4.1,4.1)
        return u,slow,np.maximum(.0,u-slow-.019),np.maximum(0.,response(.71,2.45)-slow-.006)
    def avg(u):
        return float(np.average(u,weights=w))
    raw,low,peaks,sustained=[avg(abs(a-b)) for a,b in zip(tone(photo),tone(img))]
    bias=abs(avg(img-photo))
    loss=raw+.58*low+1.72*peaks+2.15*sustained+.30*bias
    return dict(loss=loss,raw=raw,low=low,peaks=peaks,sustained=sustained,bias=bias)


def plane(coord,target):
    """Fit the longitudinal direction of a light slot in the tangent plane."""
    xyz=np.asarray(coord,float)
    if xyz.ndim!=2 or xyz.shape[1]!=3 or len(xyz)<3 or not np.isfinite(xyz).all():
        raise ValueError('Too few returns for a lamp')
    center=xyz.mean(0)
    n=target-center
    n/=np.linalg.norm(n)
    axis=xyz-center
    axis-=np.outer(axis@n,n)
    _,s,dirs=np.linalg.svd(axis,full_matrices=False)
    if s[0]<1.e-7:
        raise ValueError('Lamp has no extent')
    up=dirs[0]*(-1. if dirs[0,2]<0 else 1.)
    side=np.cross(n,up)
    extent=axis@np.array([side,up]).T
    w,h=np.ptp(extent,axis=0)
    c=(extent.min(0)+extent.max(0))*.5
    return dict(up=up.tolist(),horizontal=side.tolist(),width=w,height=h,
                location=(center+side*c[0]+up*c[1]).tolist())


def region(view,opt=OPT):
    from .regions import masks
    from .waterline import border
    records=read(CP/'06_features/fit.json')['eyes']
    circles=np.asarray([s['observed'] for s in records])
    r=circles[:,2:]
    pad=r*opt['padding']
    size=list(view['rgb'].shape[1::-1])
    a,b=np.maximum(0,np.floor(np.min(circles[:,:2]-pad,axis=0))).astype(int)
    c,d=np.minimum(size,np.ceil(np.max(circles[:,:2]+pad,axis=0))).astype(int)
    box=list(map(int,[a,b,c,d]))
    yy,xx=np.mgrid[b:d,a:c]
    px=view['row']['face_width_px']/710.
    crops=masks(view)['eyes'][b:d,a:c]
    fields=[]
    for x,y,r0 in circles:
        r2=((xx-x)**2+(yy-y)**2)/r0**2
        fields.append(crops*np.clip((1.25-r2)*3.52,0.,1.)*np.exp(-.51*r2))
    return dict(size=size,box=box,border=border(box,size),px=px,fields=np.array(fields),
                split=reserve(xx,yy,px),rgb=view['rgb'][b:d,a:c].astype('f')/255.)


def acquire(parent,dst,view,plan,opt=OPT,backup=False):
    import os
    from .waterline import paired
    from .runtime import blender
    frame=region(view,opt)
    dst.mkdir(exist_ok=True,parents=True)
    req=dict(scene=digest(parent/'portrait.blend'),border=frame['border'],box=frame['box'],
             size=frame['size'],**plan)
    doc=dst/'plan.json'
    if doc.exists() and read(doc)!=req:
        raise ValueError('Changed specular path experiment')
    write(doc,req)
    src=dst/'records.json'
    if not src.exists():
        blender('Image formation through coated lenses','probe_strips',dst,file=parent/'portrait.blend',log=dst/'cycles.log')
    records=read(src)
    if len(records)!=len(req['steps']) or any(rec['index']!=i or rec['plan']!=digest(doc) or
               rec['sha']!=digest(dst/f'{i:03d}.png') for i,rec in enumerate(records)):
        raise ValueError('Invalid reflection path measurement')
    if not paired(records):
        if backup:
            raise ValueError('Heterogeneous image formation')
        old=os.environ.get('PORTRAIT_DEVICE')
        try:
            os.environ['PORTRAIT_DEVICE']='CPU'
            return acquire(parent,dst/'paired_cpu',view,plan,opt,True)
        finally:
            if old is None:
                os.environ.pop('PORTRAIT_DEVICE',None)
            else:
                os.environ['PORTRAIT_DEVICE']=old
    return dst


def read_images(path,layout):
    from .feedback import load_rgb
    a,b,c,d=layout['box']
    for rec in read(path/'records.json'):
        yield load_rgb(path/('%03d.png'%rec['index']),layout['size'])[b:d,a:c]


def diagnosis(parent,lab,view,opt=OPT):
    from .transport import LUMA
    w=acquire(parent,lab/'isolated',view,opt['isolate'],opt)
    frame=region(view,opt)
    photo=frame['rgb']@LUMA
    rows=[]
    base=None
    for step,rgb in zip(opt['isolate']['steps'],read_images(w,frame),strict=True):
        y=rgb@LUMA
        if base is None:
            base=y
        delta=base-y
        line=dict(step=step)
        for side,mask in zip('RL',frame['fields']):
            line[side]=dict(**rating(photo,y,mask,frame['px']),
                   mean=float(np.average(y-photo,weights=mask)),
                   shift=float(np.average(delta,weights=mask)),peak=float(np.max(delta*mask)))
        rows.append(line)
        print('Ray response',step,*[round(line[k][j],5) for k in 'RL' for j in ['loss','mean','peak']],flush=True)
    write(w/'analysis.json',rows)
    return rows


def aperture(xyz,target,kind,side,width,pad):
    """Make a rectangular emitter, facing the fitted interocular point."""
    from .window_fit import axes
    fit=plane(xyz,target)
    center=np.asarray(fit['location'])
    x,y=axes(center,0.,target)
    tilt=np.arctan2(-np.dot(fit['up'],x),np.dot(fit['up'],y))
    return dict(location=fit['location'],tilt=float(tilt),panes=[1,1],mullion=0.,
        interface=int(kind),eye=int(side),size=[max(float(fit['width']),width),float(fit['height'])+2*pad])


def ridges(photo,image,mask,px):
    """Find lines present over multiple pixels and absent or too dim in the render."""
    import cv2 as cv
    v=(mask>.0).astype(float)
    def blur(y,s):
        return cv.GaussianBlur(y,(0,0),s*px,borderType=cv.BORDER_CONSTANT)
    def sample(z,s):
        return blur(z*v,s)/np.maximum(.004,blur(v,s))
    contrast=np.maximum(0.,photo-sample(photo,3.6))
    difference=np.maximum(.0,photo-image)
    base=np.minimum(.158,.58*difference+.42*contrast)*v
    prob=base*np.clip((contrast-.007)/.025,0.,1.)*np.clip(difference/.027,0.,1.)
    radius=int(np.ceil(10.*px))
    g=np.arange(-radius,radius+1)/px
    x,y=np.meshgrid(g,g)
    stack=[]
    for angle in np.arange(0.,np.pi,.0625*np.pi):
        cs,sn=np.cos(angle),np.sin(angle)
        u,w=x*cs+y*sn,y*cs-x*sn
        def trace(foot):
            foot/=foot.sum()
            def convolve(im):
                return cv.filter2D(im,cv.CV_64F,foot,borderType=cv.BORDER_CONSTANT)
            return convolve(prob)/np.maximum(.32,convolve(v))
        ker=np.exp(-.5*(w/.789)**2-.5*(u/3.84)**2)
        profile=trace(ker.copy())
        ends=np.minimum(trace(ker*(u<-1.32)),trace(ker*(u>1.32)))
        surround=trace(np.exp(-.5*((abs(w)-2.97)/1.47)**2-.5*(u/3.56)**2))
        score=(.23*profile+.77*ends-.62*surround)*np.sqrt(mask)*np.clip(prob/.037,0.,1.)
        score[ends<.0115]=0.
        kernel=np.ones((max(3,int(3.*px)),)*2,dtype='uint8')
        for j,i in zip(*np.where((score==cv.dilate(score,kernel))&(score>.016))):
            stack.append(dict(score=float(score[j,i]),center=[int(i),int(j)],direction=[float(cs),float(sn)]))
    keep=[]
    for feature in sorted(stack,key=lambda x:-x['score']):
        if any(np.linalg.norm(np.subtract(old['center'],feature['center']))<4.3*px for old in keep):
            continue
        keep.append(feature)
        if len(keep)>=11:
            break
    return keep


def valid(q):
    if set(q)!={'front','back','iris','sclera','strength'}:
        return False
    return (.69<=q['front']<=1.21 and .28<=q['back']<=1.19 and .0<=q['strength']<=2.7
            and all(len(q[k])==2 and all(.75<=s<=1.26 for s in q[k]) for k in ('iris','sclera')))


class NoLight(ValueError):
    pass


def lines(rays,frame,image,opt=OPT):
    """Trace short and long ridges, including at the curved refracting interfaces."""
    from scipy.spatial import cKDTree
    from .transport import LUMA
    from .window_fit import axes
    px=frame['px']
    offset=frame['box'][:2]
    for side,mask in enumerate(frame['fields']):
        groups=[]
        for kind in range(3):
            k=rays[(rays[:,0]==side)&(rays[:,1]==kind)].astype(float)
            if len(k)<6:
                continue
            groups.append((kind,cKDTree(k[:,2:4]),k))
        picks=ridges(frame['rgb']@LUMA,image@LUMA,mask*frame['split'][0],px)
        peaks=[p for p in picks if p['direction'][1]>=opt['orientation'] and
              p['score']>opt['minimum_peak']][:opt['top_per_side']]
        for peak in peaks:
            center=np.add(offset,peak['center'])
            up=np.array(peak['direction'])
            ortho=up[::-1]*[1.,-1.]
            for iface,tree,k in groups:
                distance=opt['distance_m'][iface]
                def sample(u):
                    dist,ids=tree.query(u,k=5)
                    weight=1./np.maximum(.32*px,dist)**2
                    weight/=weight.sum(axis=1,keepdims=True)
                    xyz=k[ids,4:7]+distance*k[ids,7:10]
                    return dist[:,0],(xyz*weight[:,:,None]).sum(1)
                space,hits=sample(center+np.outer([-1.92,0.,1.92],ortho*px))
                if np.max(space)>1.55*px:
                    continue
                for length in opt['extent_px']:
                    extent=np.linspace(-.5,.5,23)*length*px
                    miss,origin=sample(center+np.outer(extent,up))
                    hit=miss<1.68*px
                    if hit.sum()<18:
                        continue
                    for width in opt['width_px']:
                        width_m=width*np.linalg.norm(hits[2]-hits[0])/3.84
                        card=aperture(origin[hit],opt['target_m'],iface,side,width_m,.00081)
                        pos=card['location']
                        if (pos[1]>-.18 or card['size'][0]>opt['max_width_m'] or
                              card['size'][1]<1.43*card['size'][0] or card['size'][0]<.0011):
                            continue
                        yield dict(card,center_px=center.tolist(),seed_score=peak['score'])


def trace(parent,lab):
    from .runtime import blender
    doc=lab/'trace.json'
    if not doc.exists():
        blender('Optical path sampling','probe_glass',lab,file=parent/'portrait.blend',log=lab/'trace.log')
    info=read(doc)
    if info['scene']!=digest(parent/'portrait.blend') or digest(lab/'specular.npy')!=info['hash']:
        raise ValueError('Ray paths do not match the camera')
    return np.load(lab/'specular.npy')


def predict(parent,lab,view,opt=OPT):
    """Fit nonnegative spectral amplitudes using both eyes including unwanted secondary bounces."""
    from .ocular_lighting import calibrate,pack
    from .wet_reflections import pursue
    from .specular_fit import response
    from .practicals import to_linear
    from .transport import LUMA
    from .feedback import load_rgb
    from scipy.ndimage import gaussian_filter
    frame=region(view,opt)
    a,b,c,d=frame['box']
    info=read(parent/'params.json')
    eye=info['optical_scene']
    camera=info['camera']
    ref=load_rgb(parent/'matched.png',frame['size'])[b:d,a:c]
    path=trace(parent,lab)
    original=frame['rgb']
    xyz=path[:,2:4].astype(int)-[a,b]
    # Constrain the other eye, lids and spectacle surfaces even if these
    # pixels do not belong to the detected glint.
    filt=active(xyz,np.ones(ref.shape[:2]))
    xy=xyz[filt]
    k=path[filt,1].astype(int)
    w=np.amax(frame['fields'],axis=0)
    coverage=gaussian_filter(w,3.91)
    w=(2.03*w+.225*coverage+.101)*frame['split'][0]
    offset=xy[:,1]*ref.shape[1]+xy[:,0]
    keys=np.flatnonzero(w.ravel())
    p=path[filt,4:7].astype(float)
    rays=path[filt,7:10].astype(float)
    cosine=path[filt,-1].astype(float)
    candidates=[]
    outputs=[]
    for card in lines(path,frame,ref,opt):
        pred=response(p,rays,k,cosine,card,eye['reflectance'])
        strength=np.bincount(offset,weights=pred,minlength=w.size).reshape(w.shape)
        photo=gaussian_filter(strength,.723*frame['px'])
        if (photo>.00028).sum()>=4:
            outputs.append(photo.ravel()[keys].astype('f'))
            candidates.append(card)
    if not candidates:
        raise NoLight('No elongated highlights resolved in the available irises')
    def flux(im):
        return to_linear(im,camera['gamma'],camera['exposure']).reshape(-1,3)[keys]
    delta=flux(original)-flux(ref)
    matrix=np.stack(outputs,axis=1)
    weight=w.ravel()[keys]
    chosen=pursue(matrix,delta@LUMA,weight,opt['max_strips'],opt['minimum_ratio'])
    if not chosen:
        raise NoLight('Insufficient non-negative light support')
    limit=np.array([opt['max_energy'][candidates[i]['interface']] for i in chosen])
    energy=calibrate(matrix[:,chosen],delta,weight,limit)
    emitters=pack([candidates[i] for i in chosen],energy)
    if not emitters:
        raise NoLight('No valid non-negative exposures')
    rms=lambda y:np.sqrt(np.average(np.mean(y*y,axis=1),weights=weight))
    out=dict(emitters=emitters,paths=digest(lab/'trace.json'),parent=parent.name,
        candidates=len(outputs),selected=chosen,returned_rays=len(p),fit_pixels=len(keys),
        residual=[rms(delta),rms(delta-matrix[:,chosen]@energy)])
    write(lab/'prediction.json',out)
    return out


def controls(cards,bank=None):
    """Bounded separate surface coatings, original refraction, plus off-camera reflective sources."""
    import bpy
    from .detailed import windows
    if not cards or any(not .0008<min(e['size'])<=max(e['size'])<.45 or
                    not .0<e['radiance']<=56. or not 0<=e['interface']<3 for e in cards):
        raise ValueError('Corrupt specular plane')
    glass=bpy.data.materials['AR • optical polymer'].node_tree
    rough=next(n for n in glass.nodes if n.bl_idname=='ShaderNodeBsdfAnisotropic').inputs['Roughness'].default_value
    before={o.name for o in bpy.data.objects}
    outputs=windows(dict(roughness=rough,panels=cards))
    panels=[]
    for j,socket in enumerate(outputs):
        mat=socket.id_data
        obs=[o for o in bpy.data.objects if o.name not in before and o.type=='MESH'
                and o.data.materials and o.data.materials[0].node_tree==mat]
        if len(obs)!=1:
            raise ValueError('Missing inserted narrow light')
        o=obs[0]
        o.name='Optical slot • %02d'%j
        o.data.materials[0].name='Strip emission • %02d'%j
        o['inferred_from']='Eyewear and corneal reflection in one portrait. Unknown true light placement.'
        panels.append(o)
    coef=glass.nodes['AR reflectance'].inputs[1]
    if coef.links:
        raise ValueError('Unexpected multi-coat material')
    coating=coef.default_value
    normal=glass.nodes.new('ShaderNodeNewGeometry')
    normal.name='Front and rear surfaces'
    normal.location=(-1515,595)
    weight=glass.nodes.new('ShaderNodeMapRange')
    weight.name='AR film • air and eye surfaces'
    weight.location=(-1215,590)
    glass.links.new(normal.outputs['Backfacing'],weight.inputs[0])
    glass.links.new(weight.outputs[0],coef)
    components={}
    for part in ('iris','sclera'):
        for side in 'RL':
            t=bpy.data.materials[part.title()+'.'+side].node_tree.nodes
            socket=t['Individual tissue tint'].inputs[1]
            components[part,side]=socket,np.asarray(socket.default_value).copy()
    existing=[]
    for spec in (bank or []):
        name='Window bank • %02d'%spec['index']
        o=bpy.data.objects[name]
        node=next(n for n in o.data.materials[0].node_tree.nodes if n.type=='EMISSION')
        io=node.inputs['Strength']
        if abs(io.default_value-spec['radiance'])>.0002:
            raise ValueError('Changed previous reflector')
        existing.append((io,spec['radiance']))
    def apply(q):
        levels=np.ones(len(panels)+len(existing))
        if 'step' in q:
            levels=np.asarray(q['levels'])
            if levels.shape!=(len(panels)+len(existing),) or not np.all((levels>=.1)&(levels<3.39)):
                raise ValueError('Too much incident power')
            q=q['step']
        if not valid(q):
            raise ValueError('Unbounded angular illumination')
        weight.inputs['To Min'].default_value=coating*q['front']
        weight.inputs['To Max'].default_value=coating*q['back']
        for (part,side),(socket,base) in components.items():
            socket.default_value=base*q[part]['RL'.index(side)]
        for (socket,initial),scale in zip(existing,levels[len(panels):],strict=True):
            socket.default_value=initial*scale
        for i,(obj,power,c) in enumerate(zip(panels,outputs,cards,strict=True)):
            power.default_value=q['strength']*c['radiance']*levels[i]
            obj.hide_render=q['strength']<=0.
        bpy.context.view_layer.update()
    return apply


def bracket(row):
    e,a,b,r,l,x,y=row
    return dict(strength=e,front=a,back=b,iris=[r,l],sclera=[x,y])


def inspect_glints(parent,lab,view,opt=OPT):
    pred=predict(parent,lab,view,opt)
    steps=[bracket(row) for row in opt['brackets']]
    plan=dict(seed=opt['seed'],samples=opt['trial_samples'],steps=steps,emitters=pred['emitters'])
    return acquire(parent,lab/'bracket',view,plan,opt)


def total(q,field='loss'):
    return float(np.mean([a[field] for a in q]))


def better(base,item,test=False,opt=OPT):
    g=opt['limits']
    return bool(total(item)<total(base)*g['held' if test else 'fit']
        and total(item,'raw')<=total(base,'raw')*1.004
        and total(item,'sustained')<=total(base,'sustained')*1.014
        and all(b['loss']<=a['loss']*g['loss'] and b['peaks']<=a['peaks']*g['peaks']
                    for a,b in zip(base,item,strict=True)))


def choose(rows,opt=OPT):
    valid=[i for i,r in enumerate(rows) if i and better(rows[0]['fit'],r['fit'],False,opt)]
    base=rows[0]['fit']
    def rank(i):
        q=rows[i]['fit']
        def worst(key):
            return max((r[key]+1.e-8)/(a[key]+1.e-8) for r,a in zip(q,base,strict=True))
        return (.41*total(q)/max(1.e-8,total(base))+.36*worst('loss')+
                .15*worst('peaks')+.08*worst('sustained'))
    return min(valid,key=rank,default=0)


def judge(frame):
    from .transport import LUMA
    target=frame['rgb']@LUMA
    def score(im):
        values=im@LUMA
        return {key:[rating(target,values,w*s,frame['px']) for w in frame['fields']]
                  for key,s in zip(['fit','held'],frame['split'])}
    return score


def measure_series(path,view,opt=OPT):
    frame=region(view,opt)
    test=judge(frame)
    rows=[]
    for i,im in enumerate(read_images(path,frame)):
        x=test(im)
        rows.append(x)
        print('Slit response',i,*[round(total(x[k],e),5) for k in ('fit','held')
                for e in ['loss','raw','sustained','peaks']],flush=True)
    pick=choose(rows,opt)
    ok=bool(pick and better(rows[0]['held'],rows[pick]['held'],True,opt))
    res=dict(chosen=pick,accepted=ok,scores=rows,measurements=digest(path/'records.json'))
    write(path/'scores.json',res)
    return res


def schedule(n,m):
    """Orthogonal radiance codes, with independent positive-power check mixtures."""
    from scipy.linalg import hadamard
    if not (1<=n and 0<=m and n+m<16):
        raise ValueError('Too many lamps for independent calibration')
    other=np.random.default_rng(754900).uniform(-.92,.92,(3,n+m))
    x=np.vstack([hadamard(16)[:,1:n+m+1],other])
    x[:,:n]=1.34+x[:,:n]*1.13
    x[:,n:]=1.18+x[:,n:]*.849
    return x


def radiometry(exposures,target,weight,codes,n):
    """Linear response with the transmission of every panel held constant."""
    from scipy.optimize import lsq_linear
    support=weight>0.
    w=weight[support,None]*np.array([[.52,1.,.38]])
    q=np.asarray(exposures,float)[:,support].reshape(19,-1)
    goal=target[support].ravel()
    initial=codes[:16].mean(0)
    basis=codes[:16]-initial
    t=(basis.T@q[:16])/np.sum(basis*basis,axis=0)[:,None]
    mean=np.mean(q[:16],axis=0)
    residual=goal-mean
    m=w.ravel()
    def rms(v):
        return float(np.sqrt(np.sum(m*v*v)/np.sum(m)/max(1,v.size/len(m))))
    test=rms(q[16:]-mean-(codes[16:]-initial)@t)
    ratio=test/max(.00001,rms(q[16:]-mean))
    scale=np.sqrt(m)
    A=t.T*scale[:,None]
    r=residual*scale
    power=np.sum(A*A,axis=0)
    alpha=.0123*np.maximum(power,.172*np.mean(power))+.000008
    F=np.vstack([A,np.diag(np.sqrt(alpha))])
    b=np.r_[r,np.zeros(len(t))]
    lower=np.r_[np.full(n,.184),np.full(len(t)-n,.353)]
    upper=np.r_[np.full(n,3.32),np.full(len(t)-n,2.815)]
    ls=lsq_linear(F,b,bounds=(lower-initial,upper-initial),tol=2.e-11)
    response=initial+ls.x
    return response,dict(held=test,ratio=ratio,before=rms(residual),after=rms(residual-ls.x@t),
                         magnitude=power,levels=response,steps=ls.nit)


def modulation(parent,lab,view,opt=OPT):
    pred=predict(parent,lab,view,opt)
    prior=read(parent/'params.json')['optical_scene']['detailed']['window']['panels']
    s=opt['transfer']
    candidates=[i for i,u in enumerate(prior) if max(u['size'])>s['wide']]
    n=len(pred['emitters'])
    m=min(15-n,len(candidates))
    bank=[dict(index=i,radiance=prior[i]['radiance']) for i in candidates[:m]]
    code=schedule(n,m)
    trials=[dict(step=bracket(s['film']),levels=line.tolist()) for line in code]
    plan=dict(seed=s['seed'],samples=s['samples'],steps=trials,bank=bank,emitters=pred['emitters'])
    return acquire(parent,lab/'codes',view,plan,opt)


def solve(parent,lab,view,opt=OPT):
    from .practicals import to_linear
    frame=region(view,opt)
    origin=modulation(parent,lab,view,opt)
    spec=read(origin/'plan.json')
    code=np.array([u['levels'] for u in spec['steps']])
    camera=read(parent/'params.json')['camera']
    w=(.084+np.amax(frame['fields'],axis=0)*1.6)*frame['split'][0]
    def transform(image):
        return to_linear(image,camera['gamma'],camera['exposure']).reshape(-1,3)
    images=np.stack([transform(im) for im in read_images(origin,frame)])
    levels,proof=radiometry(images,transform(frame['rgb']),w.ravel(),code,len(spec['emitters']))
    info=dict(levels=levels,transfer=proof,records=digest(origin/'records.json'),
              bank=spec['bank'],emitters=spec['emitters'])
    write(lab/'inverse.json',info)
    print('Reflected lamp check',*[round(proof[k],6) for k in ['held','ratio','before','after']],levels,flush=True)
    return info


def proposals(parent,lab,view,opt=OPT):
    est=solve(parent,lab,view,opt)
    proof=est['transfer']
    s=opt['transfer']
    if (proof['held']>s['proof_max_error'] or proof['ratio']>s['proof_max_fraction'] or
        proof['after']>=proof['before']):
        raise NoLight('The independent lamp estimates were inconsistent in Cycles')
    n=len(est['emitters'])
    levels=est['levels']
    direct=bracket(s['film'])
    trials=[bracket(opt['brackets'][0])]
    for mix,outer,inner in s['mixes']:
        control=dict(direct,front=direct['front']*outer,back=direct['back']*inner)
        gains=np.clip(1.+mix*(levels-1.),.11,3.37)
        trials.append(dict(step=control,levels=gains.tolist()))
    plan=dict(seed=opt['seed']+1891,samples=opt['trial_samples'],steps=trials,
              bank=est['bank'],emitters=est['emitters'])
    return acquire(parent,lab/'transferred',view,plan,opt)


def selection(parent,lab,view,opt=OPT):
    evidence=diagnosis(parent,lab,view,opt)
    initial=measure_series(inspect_glints(parent,lab,view,opt),view,opt)
    try:
        w=proposals(parent,lab,view,opt)
        q=measure_series(w,view,opt)
    except NoLight as err:
        w=None
        q=dict(accepted=False,reason=str(err))
    result=dict(accepted=False,initial=initial,transfer=q,preliminary=evidence)
    if initial['accepted'] and (not q['accepted'] or
            total(initial['scores'][initial['chosen']]['fit'])<total(q['scores'][q['chosen']]['fit'])):
        w=inspect_glints(parent,lab,view,opt)
        q=initial
    if q['accepted']:
        request=read(w/'plan.json')
        check=dict(steps=[request['steps'][0],request['steps'][q['chosen']]],
                   samples=opt['verification_samples'],seed=opt['seed']+7707,emitters=request['emitters'],
                   bank=request.get('bank',[]))
        folder=acquire(parent,lab/'proof',view,check,opt)
        final=measure_series(folder,view,opt)
        result.update(accepted=final['accepted'],verification=final,emitters=check['emitters'],
                      bank=check['bank'],step=check['steps'][1])
    write(lab/'assessment.json',result)
    return result


def install(folder,data):
    import bpy
    if bpy.context.scene.camera.name!='Camera • reference':
        raise ValueError('Narrow lights require the estimated camera')
    fn=controls(data['emitters'],data['bank'])
    fn(data['step'])
    write(folder/'strips.json',dict(fitted_lights=len(data['emitters']),prior_sources=len(data['bank']),
                                   parameters=data,changes_geometry=False))


def proposal(parent,folder,cfg,view):
    """Estimate rectangular reflected light sources from contiguous bright tracks. Measure the four dielectric transmissions and corneal return. Test the joint emitters and surface coatings on a reserved spatial subset and a different sampling sequence before rerendering the complete frame."""
    path=folder/'reflection'
    outcome=selection(parent,path,view)
    if not outcome['accepted']:
        raise NoLight('No strip-light adjustment generalized to both eyes')
    params={key:outcome[key] for key in ['step','bank','emitters']}
    cfg['native']=dict(strips=params)
    cfg['quality']=read(parent/'params.json')['quality']
    return dict(measured=digest(path/'assessment.json'),parameters=cfg['native'],
                inferred='Optical coating, lamp size and source direction from a single view, non-unique.',settings=OPT)


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .complexion import consistency
    from .feedback import load_rgb
    view=selected()[0]
    frame=region(view)
    abcd=frame['box']
    a,b,c,d=abcd
    score=judge(frame)
    A,B=[score(load_rgb(path/'matched.png',frame['size'])[b:d,a:c]) for path in (parent,folder)]
    validation=consistency(parent,folder,before,after,['eyes','periocular'])
    g=OPT['limits']
    ok=(better(A['fit'],B['fit']) and better(A['held'],B['held'],True)
       and validation['regional'][1,0]<validation['regional'][0,0]*g['eye']
       and validation['dino'][1]<validation['dino'][0]*g['dino']
       and validation['aligned'][1]>validation['aligned'][0]-g['aligned']
       and validation['delta_e'][1,0]<validation['delta_e'][0,0]+g['tone'])
    return bool(ok),dict(before=A,after=B,**validation)


def main():
    from .revision import search
    base=WORK/read(WORK/'epithelium.json')['best']
    info=read(base/'params.json')
    scene=info.get('optical_scene',{})
    panels=scene.get('detailed',{}).get('window',{}).get('panels')
    valid=bool(panels and (base/'optics.npz').is_file() and len(scene.get('color_gain',{}))==4)
    search('epithelium','ocular_strips','p147_strips',proposal,criterion,'front eye face bare_face left45 right45',
           '' if valid else 'No fitted coating or active illuminated source',errors=(NoLight,))


if __name__=='__main__':
    main()
