"""Resolve a finite rear eyewire profile from shadows, preserving front-camera projection."""
from .common import CP,ROOT,read,write,digest
import numpy as np

WORK=CP/'feedback'
OPT=read(ROOT/'configs/sightline.json')


class NoSection(ValueError):
    pass


def setback(p,eye,param,opt=OPT):
    gain=np.asarray(param,float)
    limits=opt['limits']
    if (p.ndim!=3 or p.shape[1:]!=(20,3) or gain.shape!=(2,) or
        not np.all((gain>=limits['lower'])&(gain<=limits['upper'])) or
        np.min(eye[2]-p[:,:,2])<=5. or not np.isfinite(p).all()):
        raise ValueError('Bad sight-line adjustment')
    if not gain.any():
        return p.copy()
    center=p.mean(1)
    y=center[:,1]
    v=np.clip(.5+2.1*((y-y.min())/max(.0001,np.ptp(y))-.5),0.,1.)
    curve=v*v*(3.-2.*v)
    reach=gain[0]+(gain[1]-gain[0])*curve
    # A smooth rear-only offset. Depth is measured in a common coordinate
    # frame and the entire change is along each vertex's original camera ray.
    z=p[:,:,2]
    neg=np.maximum(0.,center[:,None,2]-z)
    weight=neg/np.maximum(.001,neg.max(1,keepdims=True))
    relief=reach[:,None]*weight**1.34
    return p+(p-eye)*((relief/(eye[2]-z))[:,:,None])


def audit(p,q,eye,opt=OPT):
    from .frame_section import panels
    limits=opt['limits']
    def project(z):
        return 2000.*(z-eye)[...,:2]/(eye[2]-z[...,2:])
    a,b=panels(p),panels(q)
    before,after=[np.linalg.norm(x,axis=-1) for x in (a,b)]
    ratio=after/np.maximum(1.e-12,before)
    direction=(a*b).sum(-1)/np.maximum(1.e-12,before*after)
    movement=np.linalg.norm(q-p,axis=-1)
    front=movement[p[:,:,2]>=p[:,:,2].mean(1)[:,None]].max()
    pixel=np.max(abs(project(p)-project(q)))
    ok=bool(np.all(np.isfinite(q)) and ratio.max()<limits['ratio'] and ratio.min()>.45
            and direction.min()>limits['turn'] and pixel<limits['pixel'] and front<limits['front'])
    return dict(safe=ok,front_mm=front,pixel_shift=pixel,displacement_mm=movement.max(),
                area_ratio=[ratio.min(),ratio.max()],min_cos=direction.min())


def trace_cost(target,render,u):
    from .practicals import darkness
    a,b=[darkness(v,u) for v in [target,render]]
    slope=abs(np.diff(target,axis=1)-np.diff(render,axis=1)).mean()
    delta=np.abs(target-render)
    contrast=abs(a-b).mean()
    centre=abs(u)<.23
    core=delta[:,centre].mean()
    tone=delta.mean()
    cost=.77*tone+.84*core+.54*contrast+.74*slope
    return dict(tone=tone,contrast=contrast,slope=slope,core=core,cost=cost,observed=[a.mean(),b.mean()])


def improved(a,b,threshold,opt=OPT):
    g=opt['gate']
    return bool(b['cost']<a['cost']*threshold and
             all(b[k]<a[k]*g[k]+1.e-6 for k in ['tone','wire','core']) and
             all(u<=v+g['contrast'] for v,u in zip(a['contrast'][:2],b['contrast'][:2],strict=True)))


def select(rows,opt=OPT):
    events=[i for i,row in enumerate(rows) if improved(rows[0]['fit'],row['fit'],opt['gate']['fit'],opt)]
    return min(events,key=lambda i:rows[i]['fit']['cost'],default=0)


def accept(a,b,opt=OPT):
    return all(improved(a[k],b[k],opt['gate'][k],opt) for k in ['fit','held'])


def control(options):
    import bpy
    from . import scene
    eye=np.asarray(bpy.context.scene.camera.location)@scene.BASIS*1000.
    parts=[bpy.data.objects['Eyewire.'+side] for side in 'RL']
    def vertices(ob):
        if not np.allclose(ob.matrix_local,np.eye(4),atol=1.e-6):
            raise ValueError('Changed camera-relative wire coordinates')
        a=np.empty(3*len(ob.data.vertices),'f')
        ob.data.vertices.foreach_get('co',a)
        return a.reshape(-1,20,3)@scene.BASIS*1000.
    original=list(map(vertices,parts))
    def apply(v):
        info={}
        for part,p in zip(parts,original,strict=True):
            q=setback(p,eye,v)
            record=audit(p,q,eye)
            if not record['safe']:
                raise ValueError('Unsafe section '+str(record))
            part.data.vertices.foreach_set('co',np.ascontiguousarray(scene.world(q),'f').ravel())
            part.data.update()
            stored=vertices(part)
            if np.max(abs(stored-q))>.000031:
                raise ValueError('Incorrect rim deformation')
            part['rear_extension_mm']=v
            part['fitted_from']='Shadows in one view. Rear depth remains an estimate.'
            info[part.name]=dict(record,change_mm=v,max_residual_mm=abs(stored-q).max())
        return info
    return apply


def install(folder,spec):
    write(folder/'sight.json',control({})(spec['step']))


def box(src,view,opt=OPT):
    from .wire_profile import layout
    from .practicals import sections
    setup,_,_,px,_=layout(src,view)
    box=setup['box']
    xy=sections(view['ann']['cast_shadow_bands'],1.)[0].reshape(-1,2)
    margin=round(px*18)
    start=np.minimum(box[:2],np.floor(xy.min(0)-margin))
    end=np.maximum(box[2:],np.ceil(xy.max(0)+margin))
    size=np.asarray(view['rgb'].shape[1::-1])
    if np.any(start<0.) or np.any(end>size):
        raise NoSection('The upper face is cropped')
    return np.r_[start,end].astype(int).tolist()


def capture(src,lab,view,opt=OPT):
    from .optical_series import series
    lab.mkdir(exist_ok=True,parents=True)
    rect=box(src,view,opt)
    path=series(src,lab,view,'sightline',{},opt['controls'],rect,opt['seed'],opt['probes'])
    return dict(source=src.name,path=path,backend=read(path/'series.json')[0]['device'],
                renderer=digest(path/'series.json'),box=rect)


def reader(parent,view,opt=OPT):
    from .wire_profile import reader as metal
    from .practicals import sections,scan
    from .feedback import load_rgb
    from .regions import blur
    from .transport import LUMA
    span=opt['band_indices']
    px=view['row']['face_width_px']/710.
    def level(rgb):
        return blur(rgb@LUMA,1.92*px)
    ref=level(view['rgb'].astype('f')/255.)
    guides=[]
    for idx in span:
        path=sections([view['ann']['cast_shadow_bands'][idx]],1.)
        xy,_,u,_=path
        reserve=(np.arange(len(xy))//3+idx)%4==1
        guides.append((xy,u,scan(ref,xy),reserve))
    frame=metal(parent,view)[-1]
    def score(path):
        img=level(load_rgb(path))
        wire=frame(path)
        data={}
        for key,hold in [('fit',False),('held',True)]:
            vals=[]
            for xy,u,target,keep in guides:
                active=keep==hold
                vals.append(trace_cost(target[active],scan(img,xy[active]),u))
            result={item:np.average([x[item] for x in vals],weights=opt['band_weights'])
                    for item in ['tone','core','cost','slope']}
            result['contrast']=[x['contrast'] for x in vals]
            result['wire']=wire[key]['score']
            result['wire_record']=wire[key]
            result['cost']+=.26*result['wire']
            result['bands']=vals
            data[key]=result
        return data
    return score


def check_parent(src,parent):
    a,b=[read(p/'params.json') for p in [src,parent]]
    if (any(a[k]!=b[k] for k in ['light','glasses','camera','material']) or
        a['optical_scene']['bevel']!=b['optical_scene']['bevel'] or
        any(digest(src/k)!=digest(parent/k) for k in ['delta.npy','optics.npz'])):
        raise NoSection('Unregistered camera or optical frame')


def study(src,folder,view,opt=OPT):
    series=capture(src,folder/'measure',view,opt)
    judge=reader(src,view,opt)
    results=[]
    for i,step in enumerate(opt['controls']):
        trial=judge(series['path']/f'{i:03d}.png')
        results.append(trial)
        print('Rear section',i,step,*(round(trial[k][m],6) for k in ['fit','held']
                            for m in ['cost','wire','tone']),flush=True)
    k=select(results,opt)
    passes=accept(results[0],results[k],opt)
    record=dict(source=series,trials=results,control=k,step=opt['controls'][k],pass_both=passes)
    write(folder/'rear.json',record)
    return record


def proposal(parent,folder,cfg,view):
    """Adjust the back of the metal eyewire along the actual camera rays. Keep the front surface and covering bevel fixed. Recover section depths only when both held arcs and wire profiles agree; the rear shape remains inferred."""
    src=WORK/read(WORK/'beard_cut.json')['best']
    check_parent(src,parent)
    result=study(src,folder,view)
    if not result['pass_both']:
        raise NoSection('No safe rear gauge recovered on the other arcs')
    cfg.update(quality=OPT['samples'],native=dict(sightline=dict(step=result['step'])))
    return dict(calibration=src.name,step=result['step'],proof=digest(folder/'rear.json'))


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .complexion import consistency
    from .mount import inspect
    from .wire_profile import physical
    report=inspect(folder,folder/'mount')
    gaps={k:v['min_gap_mm'] for k,v in report['surfaces'].items() if k.startswith('Eyewire')}
    geo=read(folder/'sight.json')
    ok=physical(report) and min(gaps.values())>OPT['guard_mm'] and all(v['safe'] for v in geo.values())
    measure=reader(parent,selected()[0])
    a,b=[measure(p/'matched.png') for p in [parent,folder]]
    features=consistency(parent,folder,before,after,['glasses','skin','eyes','head'])
    g=OPT['gate']
    ok=(ok and accept(a,b) and features['dino'][1]<features['dino'][0]*g['dino'] and
        features['regional'][1,0]<features['regional'][0,0]*g['frame'] and
        features['aligned'][1]>features['aligned'][0]-g['shared'] and
        features['delta_e'][1,0]<features['delta_e'][0,0]+g['color'] and
        features['delta_e'][1,1]<features['delta_e'][0,1]+g['skin'])
    return bool(ok),dict(before=a,after=b,change=geo,clearance_mm=gaps,verified=physical(report),**features)


if __name__=='__main__':
    from .revision import search
    from .analyze_photos import selected
    from .wire_profile import FrameRejected
    ann=selected()[0]['ann']
    ready=len(ann.get('cast_shadow_bands',[]))>=5 and bool(ann.get('frames'))
    search('beard_lustre','sightline','p165_setback',proposal,criterion,'front left45 right45 face right90 left90',
            '' if ready else 'No marked rim profile or shadow observations',errors=(NoSection,FrameRejected))
