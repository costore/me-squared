"""Fit the visible contour and highlights of the nose bridge in camera space and realize it on the metal."""
import numpy as np
from .common import CP,ROOT,read,write,digest
WORK=CP/'feedback'


def photometric(signal,d):
    """Remove only the neighboring skin illumination in the profile comparison."""
    edges=np.stack([np.median(signal[:,d<-7.52],axis=1),np.median(signal[:,d>7.52],axis=1)],axis=1)
    field=edges[:,:1]+np.diff(edges,axis=1)*np.clip(.5+d[None,:]/16.,0.,1.)
    return signal/np.maximum(.168,field)


def align(image,photo,d,hold):
    """Regularized center and section recovery relative to the previous Cycles sweep."""
    from scipy.optimize import least_squares
    from scipy.interpolate import CubicSpline
    from scipy.ndimage import map_coordinates
    if (image.shape!=photo.shape or len(d)!=image.shape[1] or len(hold)!=len(photo)
            or np.sum(~hold)<24 or not np.isfinite([image,photo]).all() or not np.allclose(np.diff(d),d[1]-d[0])):
        raise ValueError('Incomplete cross sections of bridge')
    t=np.linspace(0.,1.,len(image))
    u=np.linspace(0.,1.,9)
    basis=CubicSpline(u,np.eye(9),bc_type='natural')(t)[:,1:-1]
    baseline=np.minimum(1.08,photometric(image,d))
    reference=np.minimum(1.05,photometric(photo,d))
    active=(~hold)&(t>.079)&(t<.921)
    weight=np.exp(-((np.abs(d)-4.05)/3.25)**4)*.84+.16
    span=weight>0.
    j=np.arange(len(image))[active][:,None]
    dist=d[None,span]
    ref=reference[active]
    def residual(theta):
        shift,width=(basis[active]@theta.reshape(-1,2)).T
        xy=(dist-shift[:,None])*np.exp(-width[:,None])
        i=(xy-d[0])/(d[1]-d[0])
        rendered=map_coordinates(baseline,[np.broadcast_to(j,i.shape),i],order=1,mode='nearest')
        err=(rendered-ref)*weight
        regular=np.vstack((np.zeros((1,2)),theta.reshape(-1,2),np.zeros((1,2))))
        return np.r_[err.ravel(),(.13*regular*[1.,4.55]).ravel(),
                     (.44*np.diff(regular,n=2,axis=0)*[1.,4.55]).ravel()]
    start=np.zeros(14)
    bounds=np.tile([1.83,.264],7)
    sol=least_squares(residual,start,bounds=(-bounds,bounds),loss='soft_l1',f_scale=.19,
                      max_nfev=45,ftol=1.e-6)
    def score(p):
        return float(np.mean(np.abs(residual(p)[:ref.size])))
    offset,log_width=(basis@sol.x.reshape(-1,2)).T
    return dict(offset=offset,log_width=log_width,residual=[score(start),score(sol.x)],
                 coefficients=sol.x.reshape(-1,2),iterations=sol.nfev)


def panels(p):
    a=p[1:]-p[:-1]
    b=np.roll(p,-1,axis=1)-p
    return np.stack([np.cross(a,b[:-1]),np.cross(np.roll(a,-1,axis=1),b[1:])])


def modify(v,motion,parameters):
    """Move the entire curved section, keep both welded tips and preserve phase."""
    v=np.asarray(v,float)
    motion=np.asarray(motion,float)
    offset,scale,depth,roll,exponent=parameters
    if (v.shape!=(40,18,3) or motion.shape!=(len(v),2) or not np.isfinite(motion).all()
            or np.max(abs(motion[:,0]))>.392 or np.max(abs(motion[:,1]))>.32
            or not .72<exponent<1.351 or not (0<=offset<=1.38 and 0<=scale<=1.45)
            or abs(roll)>.27 or abs(depth)>.37):
        raise ValueError('Unsupported bridge gauge')
    center=v.mean(1)
    u=v[:,0]-center
    r=np.linalg.norm(u,axis=1,keepdims=True)
    u=u/r
    angle=np.arange(18)*np.pi/9
    z=(v-center[:,None,:]).transpose(0,2,1)@np.sin(angle)/9.
    h=np.linalg.norm(z,axis=1,keepdims=True)
    z=z/h
    if not (.59<r.min()<=r.max()<.84 and .75<h.min()<=h.max()<1.03):
        raise ValueError('Unrecognized rolled edge')
    strength=np.sin(np.linspace(0.,np.pi,len(v)))**.69
    diag=1.+strength[:,None]*(exponent-1.)
    def term(x):
        return np.sign(x)*abs(x)**diag
    a=term(np.cos(angle))
    b=term(np.sin(angle))
    tilt=roll*strength[:,None]
    s=r*np.exp(scale*motion[:,1:])*a
    g=h*np.exp(depth*strength[:,None])*b
    x=s*np.cos(tilt)-g*np.sin(tilt)+offset*motion[:,:1]
    y=s*np.sin(tilt)+g*np.cos(tilt)
    q=center[:,None,:]+u[:,None,:]*x[:,:,None]+z[:,None,:]*y[:,:,None]
    q[[0,-1]]=v[[0,-1]]
    raw,new=panels(v),panels(q)
    size=np.linalg.norm(new,axis=-1)
    area=np.linalg.norm(raw,axis=-1)
    cos=np.sum(new*raw,axis=-1)/np.maximum(1.e-14,area*size)
    move=np.linalg.norm(q-v,axis=-1).max()
    ratio=size/np.maximum(1.e-14,area)
    safe=move<.623 and cos.min()>.744 and ratio.min()>.389 and ratio.max()<2.38
    return q,dict(maximum_mm=move,min_cos=cos.min(),min_area=ratio.min(),max_area=ratio.max(),safe=bool(safe))


def grade(photo,image,d,keep):
    a,b=photo[keep],image[keep]
    u,v=photometric(a,d),photometric(b,d)
    support=np.abs(d)<7.1
    def avg(s):
        return float(np.mean(abs(s[:,support])))
    dark=lambda z:np.clip((.7-z)*1.907,0.,1.)
    raw=avg(a-b)
    outline=avg(dark(u)-dark(v))
    edge=avg(np.gradient(u-v,d,axis=1))
    gloss=avg(np.maximum(0.,a-.228)-np.maximum(0.,b-.228))
    interior=np.abs(d)<2.4
    pigment=float(np.mean(np.abs(a[:,interior]-b[:,interior])))
    return dict(loss=raw+.319*outline+.368*edge+.57*gloss+.35*pigment,
                raw=raw,outline=outline,edge=edge,gloss=gloss,pigment=pigment)


def layout(parent,view):
    from .camera import Camera
    from .raster import sample
    from .transport import LUMA
    from scipy.interpolate import CubicSpline
    p=np.load(parent/'optics.npz')['bridge']
    camera=Camera.from_dict(read(CP/'03_relief/fit.json')['cameras'][0])
    xy=camera.project(p)
    if len(p)!=40 or np.sum(np.diff(xy[:,0])<.03)>1:
        raise ValueError('Unrecognized bridge')
    scale=view['row']['face_width_px']/710.
    count=97
    t=np.linspace(0.,1.,count)
    u=np.linspace(0.,1.,len(p))
    path=CubicSpline(u,xy)(t)
    axes=np.gradient(path,axis=0)[:,::-1]*[-1.,1.]
    axes/=np.linalg.norm(axes,axis=1,keepdims=True)
    d=np.linspace(-12.,12.,97)
    coords=path[:,None,:]+d[None,:,None]*scale*axes[:,None,:]
    z=camera.depth(p)/camera.f
    reference=sample((view['rgb']/255.).astype('f')@LUMA,coords)
    hold=np.arange(count)//4%5==2
    return dict(coords=coords,t=t,u=u,z=z,d=d,scale=scale,target=reference,held=hold,
                inspect=(t>.098)&(t<.906),size=list(view['rgb'].shape[1::-1]))


def profile(path,f):
    from .feedback import load_rgb
    from .transport import LUMA
    from .raster import sample
    return sample(load_rgb(path,f['size'])@LUMA,f['coords'])


def displacement(parent,view):
    f=layout(parent,view)
    ref=profile(parent/'matched.png',f)
    record=align(ref,f['target'],f['d'],f['held'])
    d=np.interp(f['u'],f['t'],record['offset'])*f['scale']*f['z']
    log=np.interp(f['u'],f['t'],record['log_width'])
    matrix=np.stack([d,log],axis=1)
    return dict(fit=record,motion=matrix)


def compare(parent,view):
    f=layout(parent,view)
    def evaluate(path):
        sec=profile(path,f)
        return {k:grade(f['target'],sec,f['d'],m&f['inspect']) for k,m in
            [('fit',~f['held']),('held',f['held'])]}
    return evaluate


OPT=read(ROOT/'configs/bridge-fit.json')


def control(data):
    import bpy
    from . import scene
    from .trace_reflection import index,MAIN
    obj=bpy.data.objects['Bridge']
    raw=np.empty(len(obj.data.vertices)*3,'f')
    if not np.allclose(obj.matrix_world,np.eye(4),atol=1.e-7):
        raise ValueError('Changed bridge placement')
    obj.data.vertices.foreach_get('co',raw)
    points=(raw.reshape(40,18,3)@scene.BASIS*1000.)
    glass=obj.data.materials[0].copy()
    glass.name='Bridge • black plum alloy'
    obj.data.materials[0]=glass
    bsdf=glass.node_tree.nodes['Principled BSDF']
    rough=bsdf.inputs['Roughness']
    finish=bsdf.inputs['Coat Roughness']
    rough0,coat0=rough.default_value,finish.default_value
    head=index(bpy.data.objects[MAIN],True)
    def apply(opt):
        from mathutils import Vector
        if opt is None:
            q=points
            info=dict(safe=True,maximum_mm=.0,min_cos=1.,min_area=1.,max_area=1.)
            rough.default_value=rough0
            finish.default_value=coat0
        else:
            q,info=modify(points,np.array(data['motion']),opt[:5])
            if (not .52<=opt[5]<=1.58 or not .49<=opt[6]<=1.67):
                raise ValueError('Unsupported metal response')
            rough.default_value=rough0*opt[5]
            finish.default_value=coat0*opt[6]
        xyz=np.ascontiguousarray(scene.world(q),'f')
        gap=min(head.find_nearest(Vector(x))[3] for x in xyz.reshape(-1,3))*1000.
        info.update(clearance_mm=gap,roughness=rough.default_value,coat=finish.default_value)
        if not info['safe'] or gap<.105:
            raise ValueError('Unsafe bridge '+str(info))
        obj.data.vertices.foreach_set('co',xyz.ravel())
        obj.data.update()
        obj['profile_source']='Reference camera, bounded contour fit with fixed weld locations'
        bpy.context.view_layer.update()
        return info
    return apply


def install(folder,spec):
    info=control(spec)(spec['metal'])
    write(folder/'bridge.json',info)


def observed(parent,view):
    from .raster import sample
    from .feedback import load_rgb
    from .transport import LUMA
    from .practicals import sections
    fn=compare(parent,view)
    band=view['ann']['cast_shadow_bands'][1]
    points,weights,u,radius=sections([band],1.)
    image=view['rgb'].astype('f')/255.
    source=sample(image@LUMA,points)
    size=list(image.shape[1::-1])
    reserve=np.arange(len(points))//2%4==1
    def inspect(path):
        score=fn(path)
        target=sample(load_rgb(path,size)@LUMA,points)
        for key,mask in [('fit',~reserve),('held',reserve)]:
            score[key]['shadow']=float(np.average(abs(target[mask]-source[mask]),weights=weights[mask]))
        return score
    return inspect


def measure(parent,lab,view,trials,seed,samples,opt=OPT):
    from .optical_series import series
    f=layout(parent,view)
    coord=f['coords'].reshape(-1,2)
    pad=np.array(opt['margin'])*f['scale']
    rect=np.r_[np.maximum(0,np.floor(coord.min(0)-pad[:2])),np.minimum(f['size'],np.ceil(coord.max(0)+pad[2:]))].astype('i').tolist()
    motion=displacement(parent,view)
    write(lab/'shape.json',motion)
    out=series(parent,lab,view,'bridge',dict(motion=motion['motion']),trials,rect,seed,samples)
    fn=observed(parent,view)
    scores=[]
    for i,t in enumerate(trials):
        r=fn(out/f'{i:03d}.png')
        scores.append(r)
        print('Metal section',i,*[round(r[k][l],5) for k in ('fit','held')
                     for l in ('loss','outline','gloss','pigment','shadow')],flush=True)
    write(lab/'scores.json',dict(series=digest(out/'series.json'),scores=scores))
    return scores


def study(parent,lab,view,opt=OPT):
    return measure(parent,lab/'span',view,opt['bracket'],opt['seed'],opt['samples'],opt)


class NoBridge(ValueError):
    pass


def safe(result):
    return bool(result['safe'] and result['clearance_mm']>.105 and result['min_area']>.389
                and result['max_area']<2.38 and result['maximum_mm']<.623 and result['min_cos']>.744)


def preferred(old,new,mode='fit',opt=OPT):
    return bool(new['loss']<opt[mode]*old['loss'] and
                all(new[key]<old[key]*bound+1.e-7 for key,bound in opt['caps'].items()))


def choose(rows,opt=OPT):
    base=rows[0]['fit']
    active=[i for i,q in enumerate(rows) if i and preferred(base,q['fit'],'fit',opt)]
    def rank(i):
        z=rows[i]['fit']
        return z['loss']/max(.0001,base['loss'])+opt['shadow_weight']*z['shadow']/max(.0001,base['shadow'])
    return min(active,key=rank,default=0)


def selection(parent,lab,view,opt=OPT):
    # A change in lighting, even without geometry changes, can affect the metallic specular.
    # Derive the motion on the pre-strip parent and remeasure on the current scene as well.
    subject=WORK/read(WORK/'epithelium.json')['best']
    if any(digest(parent/x)!=digest(subject/x) for x in ('optics.npz','delta.npy')):
        subject=parent
    scores=study(subject,lab,view,opt)
    i=choose(scores,opt)
    result=dict(selected=i,accepted=False,source=subject.name,target=parent.name,
                courses=digest(lab/'span/scores.json'))
    if i and preferred(scores[0]['held'],scores[i]['held'],'held',opt):
        options=[None,opt['bracket'][i]]
        proof=measure(parent,lab/'proof',view,options,opt['seed']+137,opt['check_samples'],opt)
        control=read(lab/'proof/shape.json')['motion']
        success=all(preferred(proof[0][mode],proof[1][mode],mode,opt) for mode in ('fit','held'))
        result.update(accepted=success,checked=digest(lab/'proof/scores.json'),choice=options[1],motion=control)
    write(lab/'selection.json',result)
    return result


def proposal(parent,folder,cfg,view):
    """Move each welded section of the original nose bridge using the bounded image residual normal to its centerline. Preserve both endpoints. Fit alloy and clear coat on the bridge only and protect the cast shadow."""
    lab=folder/'metal'
    result=selection(parent,lab,view)
    if not result['accepted']:
        raise NoBridge('The fitted section did not improve the held bridge profiles and shadow together')
    spec=dict(motion=result['motion'],metal=result['choice'])
    cfg['native']=dict(bridge=spec)
    cfg['quality']=read(parent/'params.json')['quality']
    return dict(parameters=spec,evidence=digest(lab/'selection.json'),options=OPT,
                estimated='Rear surface and contact depth of the optical bridge are inferred.')


def criterion(parent,folder,before,after):
    from .complexion import consistency
    from .analyze_photos import selected
    rate=observed(parent,selected()[0])
    a,b=[rate(folder/'matched.png') for folder in [parent,folder]]
    shape=read(folder/'bridge.json')
    validation=consistency(parent,folder,before,after,['glasses','nose'])
    g=OPT['global']
    ok=(safe(shape) and all(preferred(a[k],b[k],k) for k in ['fit','held'])
        and validation['dino'][1]<validation['dino'][0]*g['dino']
        and validation['regional'][1,0]<validation['regional'][0,0]*g['frame']
        and validation['aligned'][1]>validation['aligned'][0]-g['aligned']
        and validation['delta_e'][1,0]<validation['delta_e'][0,0]+g['delta_e'])
    return bool(ok),dict(before=a,after=b,surface=shape,**validation)


def main():
    from .revision import search
    from .analyze_photos import selected
    src=WORK/read(WORK/'ocular_strips.json')['best']
    ready=(src/'optics.npz').is_file() and len(selected()[0]['ann'].get('cast_shadow_bands',[]))>=2
    search('ocular_strips','bridge_fit','p148_bridge',proposal,criterion,
          'front face left45 right45 eye bare_face','' if ready else 'No bridge shadow or registered glasses',
          errors=(NoBridge,))


if __name__=='__main__':
    main()
