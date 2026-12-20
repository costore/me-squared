"""Select a light-transmitting conjunctival insertion from its measured optical edge."""
import numpy as np
from .common import ROOT,OUT,CP,REPORT,read,write,digest
from .journal import signature

OPT=read(ROOT/'configs/plica-light.json')
PAGE=REPORT/'studies/plica'
LAB=CP/'rehearsal/plica'


def opposite(pose,right,left):
    """Change the optical axis around the actual other gaze pivot. Never move the head."""
    if (pose.shape!=(4,4) or np.linalg.norm(left-right)<.025 or not np.isfinite(pose).all()
        or not np.allclose(pose[:3,:3].T@pose[:3,:3],np.eye(3),atol=1e-5)):
        raise ValueError('A rigid camera and two eye centres are required')
    s=np.diag([-1.,1.,1.])
    p=np.eye(4)
    p[:3,:3]=s@pose[:3,:3]@s
    p[:3,3]=left+s@(pose[:3,3]-right)
    return p


def measure(im,contacts,scale,crop):
    import cv2 as cv
    if (im.ndim!=3 or im.shape[2]!=3 or len(contacts)<18 or scale<.5 or
        im.shape[:2]!=(crop[3]-crop[1],crop[2]-crop[0]) or not np.isfinite(im).all()):
        raise ValueError('Insufficient registered contact observations')
    line=np.asarray(contacts,dtype='f')
    side=OPT['span']
    x=np.arange(-side,side+1,dtype='f')
    xy=((line[:,None,:]+.5+np.column_stack([x,np.zeros_like(x)])[None])*scale-
          .5-np.array(crop[:2])).astype('f')
    if (xy.min()<0 or (np.array(im.shape[1::-1])-xy).min()<1):
        raise ValueError('Missing edge context')
    smooth=cv.GaussianBlur(im,(0,0),max(.58,.91*scale))
    values=cv.remap(smooth,xy,None,cv.INTER_LINEAR).astype(float)
    def magnitude(v):
        return np.sqrt((v*v)@np.array([.25,.54,.21]))
    gradient=magnitude((values[:,2:]-values[:,:-2])*.5)
    inside=abs(x[1:-1])<OPT['inset']
    q=np.max(gradient[:,inside],axis=1)
    uniform=(values[:,2:]-2*values[:,1:-1]+values[:,:-2])
    rough=magnitude(uniform[:,abs(x[1:-1])<.72*side])
    width=magnitude(values[:,-5:].mean(1)-values[:,:5].mean(1))
    score=lambda a:float(.52*np.median(a)+.48*np.percentile(a,85))
    return dict(peak=score(q),rough=score(np.max(rough,axis=1)),span=score(width),count=len(line))


def safe(v):
    lim=OPT['limits']
    return (set(v)==set(lim) and all(0<=v[k]<lim[k] for k in ['peak','outer','film','rough']) and
             lim['span'][0]<v['span']<lim['span'][1])


def compare(before,after,points,scale,crop):
    old,new=[measure(im,points,scale,crop) for im in (before,after)]
    delta={k:new[k]/max(.0001,old[k]) for k in ('peak','span','rough')}
    p=(np.asarray(points)+.5)*scale-.5-np.array(crop[:2])
    xx=np.arange(before.shape[1])[None,:]-np.median(p[:,0])
    yy=np.arange(before.shape[0])[:,None]-np.median(p[:,1])
    width=OPT['outside']*scale
    outside=(abs(xx)>1.47*width)|(abs(yy)>1.82*OPT['outer_row']*scale)
    film=(yy>OPT['outer_row']*scale)&(abs(xx)<width)
    error=abs(before-after).mean(2)
    if min(outside.sum(),film.sum())<35:
        raise ValueError('Missing control sites')
    delta.update(outer=float(error[outside].mean()),film=float(error[film].mean()))
    return dict(before=old,after=new,delta=delta,ok=bool(safe(delta)),score=delta['peak']+.26*delta['rough']+
               .21*abs(delta['span']-1.)+.17*delta['film']+.24*delta['outer'])


def discover():
    from .runtime import blender
    from .production_batches import on
    from .fibre_proofs import setup_contact
    label,asset,spec,info=setup_contact()
    code=lambda k:digest(ROOT/'scripts'/(k+'.py'))
    recipe=dict(settings=OPT,label=label,input=info['sha'],worker=code('probe_plica_light'),
          rays=code('trace_reflection'),source=asset.relative_to(ROOT).as_posix(),
          solver=code('plica_light'),evidence=digest(REPORT/'studies/follicles/decision.json'))
    root=LAB/signature(None,recipe,[])[:15]
    plan=root/'rig.json'
    if not plan.exists():
        write(plan,recipe)
    if read(plan)!=recipe:
        raise ValueError('Existing tissue registration changed')
    result=root/'contacts.json'
    if not result.exists():
        with on('CPU'):
            blender('Measure conjunctival contact','probe_plica_light','anatomy',plan,file=asset,log=root/'anatomy.log')
    data=read(result)
    if data['input']!=digest(plan) or set(data['views'])!={'L','R'}:
        raise ValueError('Unregistered tissue pose')
    return root,recipe,data['views']


def build(key,root,rig):
    from .runtime import blender
    from .production_batches import on
    plan=dict(key=key,input=rig['input'],treatment=OPT['profiles'][key],worker=rig['worker'],
              calibration=digest(root/'contacts.json'))
    target=root/key
    doc=target/'design.json'
    if not doc.is_file():
        write(doc,plan)
    if read(doc)!=plan:
        raise ValueError('Different ocular material')
    saved=target/'saved.json'
    if not saved.is_file():
        with on('CPU'):
            blender('Canthus '+key,'probe_plica_light','setup',doc,file=ROOT/rig['source'],log=target/'setup.log')
    edited=target/'portrait.blend'
    original=read(saved)
    if original['input']!=digest(doc) or original['sha']!=digest(edited):
        raise ValueError('Incomplete plica changes')
    return edited,original


def expose(model,record,area,side,stage,device):
    from .runtime import blender
    from . import pixel_audit
    camera=OPT[stage]
    width=camera['edge']
    scale=width/OPT['sensor']
    center=(np.array(area['center'])+.5)*scale-.5
    half=np.array(OPT['extents'])*scale
    crop=np.rint(np.r_[center-half,center+half]).astype(int).tolist()
    recipe=dict(device=device,asset=record['sha'],film=[width,round(width*.65)],projection=area,
            box=crop,worker=digest(ROOT/'scripts/probe_plica_light.py'),border=digest(ROOT/'scripts/probe_iris_flash.py'),
            samples=camera['samples'],seed=camera['seed'],treatment=record['details'][side]['falloff'])
    folder=model.parent/(stage+'-'+side+'-'+signature(None,recipe,[])[:10])
    doc=folder/'camera.json'
    if not doc.is_file():
        write(doc,recipe)
    if read(doc)!=recipe:
        raise ValueError('Camera was moved')
    receipt=folder/'receipt.json'
    if not receipt.exists():
        blender('Tear margin '+stage+' '+side+' '+model.parent.name,'probe_plica_light','capture',doc,
                     file=model,log=folder/'cycles.log')
    image=folder/'eye.png'
    q=read(receipt)
    if (digest(doc)!=q['input'] or q['image']!=digest(image) or not pixel_audit.file(image)['ok']
        or camera['samples']!=q['samples'] or camera['seed']!=q['seed']):
        raise ValueError('Unverified ocular sample')
    return dict(frame=image.relative_to(ROOT),model=model.relative_to(ROOT),asset=record['sha'],
           box=crop,scale=scale,engine=q['device'],capture=digest(receipt),image=q['image'])


def pass_through(stage,labels):
    from . import production_batches as batch
    import cv2 as cv
    cv.setNumThreads(2)
    root,recipe,views=discover()
    frames={}
    measures={}
    engine=set()
    for k in ['control',*labels]:
        model,record=build(k,root,recipe)
        frames[k]={}
        for side in OPT[stage]['eyes']:
            row=expose(model,record,views[side],side,stage,batch.preferred())
            engine.add(row['engine'])
            if len(engine)>1:
                with batch.on('CPU'):
                    return pass_through(stage,labels)
            frames[k][side]=row
            if k=='control':
                continue
            def rgb(d):
                img=cv.imread(str(ROOT/d['frame']),-1)
                if img.dtype!=np.uint16:
                    raise ValueError('RGB16 required')
                return img[:,:,::-1].astype('f')/257.
            outcome=compare(rgb(frames['control'][side]),rgb(row),views[side]['contact'],row['scale'],row['box'])
            write((ROOT/row['frame']).with_name('check.json'),outcome)
            measures.setdefault(k,{})[side]=outcome
            print(stage,k,side,'change',*[round(v,3) for v in outcome['delta'].values()],outcome['ok'],flush=True)
    selected=[k for k,values in measures.items() if all(i['ok'] for i in values.values())]
    selected.sort(key=lambda k:np.mean([q['score'] for q in measures[k].values()]))
    data=dict(setup=digest(root/'rig.json'),contact=digest(root/'contacts.json'),folder=root.relative_to(ROOT),
               views=frames,comparisons=measures,accepted=selected)
    write(PAGE/(stage+'.json'),data)
    return data


def study():
    first=pass_through('pilot',[k for k in OPT['profiles'] if k!='control'])
    order=first['accepted'][:OPT['confirm']]
    decision=dict(pilot=digest(PAGE/'pilot.json'),held=None,winner=None)
    if order:
        second=pass_through('held',order)
        decision.update(held=digest(PAGE/'held.json'),winner=next(iter(second['accepted']),None))
    print('Plica',decision['winner'],flush=True)
    write(PAGE/'decision.json',decision)
    return decision


if __name__=='__main__':
    study()
