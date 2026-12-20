"""Optimise the skin camera orientation against the same 3D cheek samples."""
import numpy as np
from .common import ROOT,CP,OUT,read,write,digest
from .macro_focus import coc,percentile
OPT=read(ROOT/'configs/macro-tilt.json')


def pose(centre,distance,azimuth,elevation):
    p,a=np.radians([azimuth,elevation])
    back=np.array([np.sin(p)*np.cos(a),-np.cos(p)*np.cos(a),np.sin(a)])
    right=np.array([np.cos(p),np.sin(p),0.])
    mat=np.eye(4)
    mat[:3,:3]=np.column_stack([right,np.cross(back,right),back])
    mat[:3,3]=centre+distance*back
    return mat


def original(matrix):
    x,y,z=matrix[:3,2]
    return np.degrees([np.arctan2(x,-y),np.arctan2(z,np.hypot(x,y))])


def project(points,matrix,lens):
    raw=(points-matrix[:3,3])@matrix[:3,:3]
    z=-raw[:,2]
    if np.min(z)<=.05:
        raise ValueError('Skin too near the focal centre')
    return raw[:,:2]*[1.,-1.]*(lens/36.)/z[:,None],z


def fit(points,weight,centre,initial,lens,opt=OPT):
    if (points.ndim!=2 or points.shape!=(len(weight),3) or len(points)<140 or initial.shape!=(4,4)
          or np.any(weight<0.) or np.sum(weight<=0.)>.91*len(points)
          or not all(np.isfinite(v).all() for v in (points,weight,initial,centre))):
        raise ValueError('Insufficient registered depth')
    weight=weight/np.sum(weight)
    central,depth=project(centre[None],initial,lens)
    distance=depth[0]
    if np.linalg.norm(central)>.0001:
        raise ValueError('Macro pivot must coincide with the central camera ray')
    base=original(initial)
    def score(x,y):
        matrix=pose(centre,distance,*(base+[x,y]))
        uv,d=project(points,matrix,lens)
        keep=np.max(np.abs(uv)/[.5,.325],axis=1)<=1.
        # Use every point even if the candidate placed it outside of the frame.
        # A worse fit must not be hidden by clipping the periphery.
        q=np.argsort(d)
        lo,mid,hi=np.interp([.07,.5,.93],np.cumsum(weight[q]),d[q])
        planes=np.r_[np.linspace(lo,hi,25),mid]
        radius=coc(d[None],planes[:,None],lens,opt['f_stop'],opt['edge'])
        penalty=(1.-np.exp(-.5*(radius/3.7)**2))+.278*np.log1p((radius/4.52)**2)
        costs=np.sum(penalty*weight,axis=1)
        best=int(np.argmin(costs))
        size=radius[best]
        return dict(cost=costs[best],score=costs[best]+opt['weight_deg']*(x*x+y*y),
               median_px=percentile(size,weight,.5),p85_px=percentile(size,weight,.85),
               fraction_3px=weight[size<=3.].sum(),inside=weight[keep].sum(),focus_m=planes[best],
               f_stop=opt['f_stop'],matrix=matrix.tolist(),offset=[x,y])
    old=score(0,0)
    lim=opt['max_angle']
    step=opt['stride']
    def window(x0,y0,r,n):
        for x in range(max(-lim,x0-r),min(lim,x0+r)+1,n):
            for y in range(max(-lim,y0-r),min(lim,y0+r)+1,n):
                curr=score(x,y)
                if curr['inside']>=opt['retention']:
                    yield curr
    best=min([old,*window(0,0,lim,step)],key=lambda v:v['score'])
    best=min([best,*window(*best['offset'],step,1)],key=lambda v:v['score'])
    accepted=bool(best['score']<old['score']*opt['improve'] and
         best['p85_px']<=old['p85_px']*opt['improve_85'] and
         best['fraction_3px']>=old['fraction_3px']+opt['minimum_coverage'] and
         best['inside']>=opt['retention'])
    return dict(qualified=accepted,incumbent=old,candidate=best,offset=best['offset'],
            n=len(weight),centre_m=centre,orientation=base,lens=lens,distance_m=distance)


def registered(opt=OPT):
    import bpy
    from mathutils.bvhtree import BVHTree
    from .build_skin_material import MAIN
    head=bpy.data.objects[MAIN]
    bpy.context.view_layer.update()
    deps=bpy.context.evaluated_depsgraph_get()
    if not head.matrix_world.is_identity:
        from .probe_glass import index
        surface=index(head,True)
    else:
        surface=BVHTree.FromObject(head,deps)
    camera=bpy.data.objects['Portrait • skin']
    initial=np.asarray(camera.matrix_world).copy()
    origin=camera.matrix_world.translation
    r=camera.matrix_world.to_3x3()
    x,y,b=(r.col[i] for i in range(3))
    centre=surface.ray_cast(origin,-b)[0]
    if centre is None:
        raise ValueError('Cheek centre not registered')
    scale=36./camera.data.lens
    points=[]
    weights=[]
    uv=[]
    for u in np.linspace(-.384,.361,81):
        for v in np.linspace(-.227,.25,53):
            d=-b+scale*(x*u-y*v)
            p,n,_,_=surface.ray_cast(origin,d)
            if p is not None:
                strength=np.exp(-.88*(((u+.001)/.237)**2+((v-.007)/.169)**2))
                points.append(list(p))
                weights.append(strength*max(.0,-n.dot(d.normalized())))
                uv.append([u,v])
    points=np.asarray(points)
    uv=np.asarray(uv)
    result=fit(points,np.asarray(weights),np.asarray(centre),initial,camera.data.lens,opt)
    width=opt['edge']
    frame=np.float64([width,round(.65*width)])
    start,_=project(points,initial,result['lens'])
    if abs(start-uv).max()*width>.019:
        raise ValueError('Skin registration differs from the sensor')
    offsets=[]
    for box in opt['regions']:
        mid=.5*(np.asarray(box)[:2]+box[2:])
        w,h=np.asarray(box)[2:]-box[:2]
        idx=int(np.argmin(np.linalg.norm(start*width+.5*frame-mid,axis=1)))
        offsets.append(idx)
    for key in ('incumbent','candidate'):
        row=result[key]
        matrix=np.asarray(row['matrix'])
        pts=points[offsets]
        coords,z=project(pts,matrix,result['lens'])
        crops=[]
        for box,mid in zip(opt['regions'],coords*width+.5*frame,strict=True):
            half=(np.asarray(box)[2:]-box[:2])//2
            start=np.rint(mid-half).astype(int)
            crops.append(np.r_[start,start+2*half].tolist())
        if np.min(crops)<0 or np.any(np.array(crops)[:,2:]>frame):
            result.update(qualified=False)
        row.update(crops=crops)
    result['registered']=points[offsets]
    return result


def assess(result,base,changed,opt=OPT):
    weights=np.asarray(opt['weights'])
    if len(base)!=len(changed) or len(base)!=len(weights):
        raise ValueError('Incomplete skin camera observations')
    def rows(items,key):
        return np.array([r[key] for r in items])
    a,b=rows(base,'loss'),rows(changed,'loss')
    if not np.isfinite(np.r_[a,b]).all() or a.min()<0. or b.min()<0.:
        raise ValueError('Invalid measurement')
    ratio=np.average(b,weights=weights)/max(1.e-8,np.average(a,weights=weights))
    age=np.average(rows(base,'noise'),weights=weights)
    noise=np.average(rows(changed,'noise'),weights=weights)
    good=(ratio<opt['test_gain'] and np.all(b<=opt['max_area_loss']*a+.006)
           and noise<=age*opt['check_noise']+.003 and min(rows(changed,'coherence'))>.15)
    return dict(approved=bool(result['qualified'] and good),ratio=ratio,noise=[age,noise],
              before=base,after=changed)


def validate(rec,lens):
    matrix=np.asarray(rec['matrix'])
    centre=np.asarray(rec['centre_m'])
    if (matrix.shape!=(4,4) or centre.shape!=(3,) or abs(rec['lens']-lens)>.0001 or
          not np.allclose(matrix[3],[0.,0.,0.,1.]) or
          not np.allclose(matrix[:3,:3].T@matrix[:3,:3],np.eye(3),atol=2.e-6) or
          np.linalg.det(matrix[:3,:3])<.999 or not .08<rec['distance_m']<.7 or
          np.linalg.norm(matrix[:3,3]-matrix[:3,2]*rec['distance_m']-centre)>2.e-6):
        raise ValueError('Invalid camera or optical pivot')
    return matrix


def sample(folder,batch,plan,opt=OPT):
    from .macro_focus import evaluate_pair
    meta=folder/'mapped.json'
    path=folder/batch
    receipt=read(path/'complete.json')
    preview=batch=='preview'
    if receipt['plan']!=digest(meta) or receipt['device'] not in ['CPU','GPU']:
        raise ValueError('Different macro orientation study')
    observations=[]
    for label in ('incumbent','candidate'):
        camera=plan[label]
        width=opt['check_size'] if preview else opt['edge']
        box=[0,0,width,round(.65*width)] if preview else camera['crops'][int(batch)]
        size=(box[3]-box[1],box[2]-box[0],3)
        patches=[]
        import cv2 as cv
        for mode in (('test',) if preview else ('sharp1','sharp2','test')):
            p=path/f'{label}_{mode}.png'
            row=read(p.with_suffix('.json'))
            seed=opt['seed']+dict(sharp1=12,sharp2=4928,test=73)[mode]
            if (row['sha']!=digest(p) or row['spec']!=digest(meta) or row['box']!=box
                or row['width']!=width or row['device']!=receipt['device'] or row['name']!=mode
                or row['samples']!=opt['check_samples' if preview else 'samples']
                or row['camera']!=label or row['active']!=(mode=='test') or row['seed']!=seed
                or abs(row['focus']-camera['focus_m'])>2.e-6 or abs(row['lens']-plan['lens'])>.0001
                or abs(row['stop']-camera['f_stop'])>.001 or
                not np.allclose(row['transform'],camera['matrix'],atol=2.e-6)):
                raise ValueError('Wrong macro projection or exposure')
            img=cv.imread(str(p),-1)
            if img is None or img.dtype!=np.uint16 or img.shape!=size:
                raise ValueError('Wrong macro sensor size')
            patches.append(cv.cvtColor(img,cv.COLOR_BGR2GRAY)/65535.)
        if not preview:
            observations.append(evaluate_pair(*patches))
    return observations


def proof(folder,source,opt=OPT):
    meta=folder/'mapped.json'
    data=read(meta)
    if data['parameters']!=opt or data['input']!=digest(source):
        raise ValueError('Unregistered skin macro sensor')
    plan=data['result']
    if not plan['qualified']:
        return dict(approved=False,model=data['input'],cause='The angle change did not improve optical coverage')
    sample(folder,'preview',plan,opt)
    for key in ('candidate','incumbent'):
        rec=dict(plan[key],distance_m=plan['distance_m'],centre_m=plan['centre_m'],lens=plan['lens'])
        matrix=validate(rec,plan['lens'])
        uv,_=project(np.asarray(plan['registered']),matrix,plan['lens'])
        pos=uv*opt['edge']+.5*np.array([opt['edge'],round(opt['edge']*.65)])
        boxes=np.array(plan[key]['crops'])
        if (np.max(abs(pos-.5*(boxes[:,2:]+boxes[:,:2])))>.51 or
            not np.array_equal(boxes[:,2:]-boxes[:,:2],np.diff(np.asarray(opt['regions']).reshape(-1,2,2),axis=1)[:,0])):
            raise ValueError('Different position or skin footprint')
    scores=[sample(folder,str(k),plan,opt) for k in range(len(opt['regions']))]
    row=assess(plan,*zip(*scores,strict=True),opt)
    option=dict(plan['candidate'],distance_m=plan['distance_m'],centre_m=plan['centre_m'],
                lens=plan['lens'],samples=plan['n'])
    validate(option,plan['lens'])
    return dict(row,model=data['input'],candidate=option,input=digest(meta),
                cameras=[plan[key]['offset'] for key in ('incumbent','candidate')])
