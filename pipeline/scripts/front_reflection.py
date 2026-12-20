"""Follow a sharp reflected patch on the frontal left lens back to its emitter."""
import os
os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR','1')
import cv2 as cv
import numpy as np
from .common import CP,ROOT,REPORT,OUT,digest,read,write
from . import studio_energy as energy
from .diffusion_rig import luma

OPT=read(ROOT/'configs/front-reflection.json')
WORK=CP/'rehearsal/frontal-optics'
INDEX=REPORT/'studies/front-reflection'


def gradient(before,after,span):
    p,q=np.array(span['a']),np.array(span['b'])
    dist=np.linalg.norm(p-q)
    if (dist<15. or before.shape!=after.shape or before.ndim!=2
        or not np.isfinite([before,after]).all() or not 1.<=span['width']<span['reach']):
        raise ValueError('Invalid reflection boundary')
    tangent=(q-p)/dist
    normal=np.array([tangent[1],-tangent[0]])
    w=span['width']
    d=span['reach']
    offsets=np.arange(-d,d+.5,.5)
    xy=np.linspace(p,q,int(dist))[:,None,:]+normal[None,None,:]*offsets[None,:,None]
    if (xy.min()<0 or (xy.max(axis=(0,1))>=np.array(before.shape[::-1])-1).any()):
        raise ValueError('Clipped edge test')
    smooth=cv.GaussianBlur((after-before).astype('f'),(0,0),1.45)
    values=cv.remap(smooth,xy.astype('f'),None,cv.INTER_LINEAR)
    left=values[:,offsets<-d+w].mean(1)
    right=values[:,offsets>d-w].mean(1)
    dx=np.abs(np.gradient(values,.5,axis=1))
    return dict(step=float(abs(np.median(left-right))),core=float(np.median(abs(left))),
               strength=float(np.median(dx.max(axis=1))),cross=np.median(values,axis=0).tolist())


def explain(parts,inside,outside):
    if (not parts or inside.dtype!=bool or outside.dtype!=bool or inside.shape!=outside.shape
        or (inside&outside).any() or min(inside.sum(),outside.sum())<64
        or any(i.shape!=inside.shape or not np.isfinite(i).all() for i in parts.values())):
        raise ValueError('A disjoint pair of registered meters is required')
    change={k:float(v[inside].mean()-v[outside].mean()) for k,v in parts.items()}
    s=sum(abs(x) for x in change.values())
    k=max(change,key=lambda x:abs(change[x])) if s>1.e-5 else None
    return dict(delta=change,source=k,fraction=abs(change[k])/s if k else 0.)


def qualified(a,b,protect):
    g=OPT['guard']
    return bool(b['strength']<=a['strength']*(1.-g['min_edge']) and b['step']<=a['step']*(1.-g['min_step'])
       and protect['outside']<g['max_other'] and protect['iris']<g['max_eye']
       and g['glint_ratio'][0]<=protect['glint']<=g['glint_ratio'][1])


def expose(label,stage,mode='frame',changes=None):
    from .journal import signature
    from .runtime import blender
    file=OUT/'digital_human.blend'
    current=read(OUT/'edit.json')
    pic=read(OUT/'renders/front.json')
    if (pic['request']['source']!=current['sha'] or digest(file)!=current['sha']
         or pic['resolution']!=[3277,4096] or digest(OUT/'renders/front.png')!=pic['sha256']):
        raise ValueError('Not the released front plate')
    inputs=OPT[stage]
    labels={'Emitter%02d'%i:name for i,name in enumerate(OPT['lights'])}
    params=dict(mode=mode,seed=inputs['seed'],spp=inputs['samples'],blend=current['sha'],
          aliases=labels,lights=list(labels),sources=list(labels)+['Room','Sweep','Residual'],film=pic['resolution'],
          reference=pic['sha256'],bounds=OPT['bounds'],worker=digest(ROOT/'scripts/probe_studio_energy.py'),
          capture=digest(ROOT/'scripts/probe_front_reflection.py'),nodes=digest(ROOT/'scripts/diffuser_nodes.py'),
          adjust=changes or {})
    folder=WORK/stage/(label+'-'+signature(None,params,[])[:12])
    doc=folder/'plan.json'
    if not doc.exists():
        write(doc,params)
    if read(doc)!=params:
        raise ValueError('Pose or light changed')
    if not (folder/'record.json').is_file():
        blender('Front lens '+label,'probe_front_reflection',doc,file=file,log=folder/'cycles.log')
    entry=read(folder/'record.json')
    model='breakdown.blend' if mode=='passes' else 'portrait.blend'
    if entry['plan']!=digest(doc) or entry['model']!=digest(folder/model):
        raise ValueError('Broken saved light proof')
    if mode!='passes' and digest(folder/'portrait.png')!=entry['image']:
        raise ValueError('Unrecognised exposure')
    return folder,entry


def rect(box):
    u,v,w,h=OPT['bounds']
    x,y,z,a=box
    if not (u<=x<z<=w and v<=y<a<=h):
        raise ValueError('Clipped sensor')
    m=np.zeros((h-v,w-u),bool)
    m[y-v:a-v,x-u:z-u]=True
    return m


def line():
    local=OPT['edge'].copy()
    for k in ('a','b'):
        local[k]=(np.asarray(local[k])-OPT['bounds'][:2]).tolist()
    return local


def sources():
    folder,receipt=expose('origin','meters','passes')
    keys=read(folder/'plan.json')['aliases']
    fields={}
    for label,sha in receipt['files'].items():
        path=folder/(label+'_0001.exr')
        if digest(path)!=sha:
            raise ValueError('Light pass changed')
        image=cv.imread(str(path),cv.IMREAD_UNCHANGED)
        if image is None or image.shape!=(*rect(OPT['inside']).shape,3) or image.dtype!=np.float32:
            raise ValueError('Incorrect light plate')
        fields[keys.get(label,label)]=image
    all_light=fields.pop('Total')
    errors=energy.balance(all_light,list(fields.values()))
    luminance=lambda a:cv.GaussianBlur(a@np.array([.0722,.7152,.2126]),(0,0),1.3)
    levels={k:luminance(rgb) for k,rgb in fields.items()}
    whole=luminance(all_light)
    region=explain(levels,rect(OPT['inside']),rect(OPT['outside']))
    detail={k:gradient(np.zeros_like(v),v,line()) for k,v in levels.items()}
    iris=energy.attribute(whole,levels,rect(OPT['iris']))
    result=dict(source=digest(folder/'record.json'),folder=folder.relative_to(ROOT),design=OPT,
        pupil=iris,comparison=region,edges=detail,balance=errors)
    write(INDEX/'lightgroups.json',result)
    print('Linear residual',errors,'mean difference',region,flush=True)
    print('Edges',[(k,round(v['strength'],5),round(v['step'],4)) for k,v in detail.items()])
    print('Iris',iris['fraction'],flush=True)
    return result


def preserve(a,b,opt=OPT):
    if (a.shape!=b.shape or not np.isfinite([a,b]).all()
            or a.shape!=rect(opt['iris']).shape):
        raise ValueError('Different lens crops')
    iris=rect(opt['iris'])
    glint=rect(opt['glint'])
    # Static test around the measured lower panel, including the outer falloff.
    other=~(rect([1865,2153,2200,2465])|iris)
    high=lambda img:float(np.quantile(img[glint],.998))
    v=np.abs(a-b)
    return dict(outside=float(v[other].mean()),iris=float(v[iris].mean()),
                all=float(v.mean()),glint=high(b)/max(.01,high(a)))


def screening():
    from .diffuser import design,OPT as profiles
    source=sources()
    name=source['comparison']['source']
    if name!='Eye • lower softbox' or source['edges'][name]['step']<.018:
        raise ValueError('Unexpected source of the left lens feature')
    changes=[design(*r) for r in profiles['bench']['lamps']]+[dict(disable=True)]
    def see(key,role='frame',adjust=None):
        p,registration=expose(key,'primary',role,adjust)
        a,b,c,d=OPT['bounds']
        film=luma(p/'portrait.png',(d-b,c-a))
        return dict(folder=p.relative_to(ROOT),record=digest(p/'record.json'),**registration),film
    a,base=see('base')
    b,guide=see('bare','bare')
    before=gradient(guide,base,line())
    test=[]
    for i,params in enumerate(changes):
        tag='rim_'+str(i)
        rec,y=see(tag,adjust={name:params})
        if any(rec[k]!=a[k] or a[k]!=b[k] for k in ('camera','focus','power','exposure','engine','lens')):
            raise ValueError('Changed emitter power or lens')
        q=gradient(guide,y,line())
        protection=preserve(base,y)
        accept=qualified(before,q,protection) and not params.get('disable')
        cost=.5*(q['step']/before['step']+q['strength']/before['strength'])
        test.append(dict(tag=tag,record=rec,profile=params,boundary=q,guard=protection,
                    cost=cost,approved=accept))
        print(tag,'step',round(q['step'],4),'strength',round(q['strength'],4),'guard',protection,accept)
    selected=min([d for d in test if d['approved']],key=lambda v:v['cost'],default=None)
    report=dict(baseline=a,bare=b,origin=before,measurements=test,selected=selected and selected['tag'],
            emitter=name,sources=digest(INDEX/'lightgroups.json'))
    write(INDEX/'selection.json',report)
    return report


if __name__=='__main__':
    screening()


def confirmation():
    rec=read(INDEX/'selection.json')
    if (rec['sources']!=digest(INDEX/'lightgroups.json') or OPT['primary']['seed']==OPT['check']['seed']):
        raise ValueError('Changed origin or duplicated seed')
    selected=next(k for k in rec['measurements'] if k['tag']==rec['selected'])
    if not selected['approved'] or selected['profile'].get('disable'):
        raise ValueError('Diagnostic changes cannot be published')
    conditions={'base':('frame',{}),'bare':('bare',{}),
              'repeat':('frame',{rec['emitter']:selected['profile']})}
    entries={}
    captures={}
    for key,(mode,lights) in conditions.items():
        folder,receipt=expose(key,'check',mode,lights)
        entries[key]=dict(folder=folder.relative_to(ROOT),record=digest(folder/'record.json'),**receipt)
        a,b,c,d=OPT['bounds']
        captures[key]=luma(folder/'portrait.png',(d-b,c-a))
    if any(any(q[p]!=entries['base'][p] for p in ('camera','exposure','lens','focus','engine','power'))
           for q in entries.values()):
        raise ValueError('Different repeated settings')
    a=gradient(captures['bare'],captures['base'],line())
    b=gradient(captures['bare'],captures['repeat'],line())
    keep=preserve(captures['base'],captures['repeat'])
    result=dict(parent=digest(INDEX/'selection.json'),samples=entries,original=a,modified=b,guard=keep,
        passes=qualified(a,b,keep),emitter=rec['emitter'],diffuser=selected['profile'])
    write(INDEX/'repeat.json',result)
    print('Repeated',a['step'],b['step'],keep,result['passes'])
    return result
