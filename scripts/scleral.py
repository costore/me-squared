"""Bilateral wet-tissue calibration on sequentially refracted Cycles measurements."""
import numpy as np
from .common import ROOT,CP,digest,read,write
OPT=read(ROOT/'configs/scleral.json')
WORK=CP/'feedback'


def experiments(opt=OPT):
    from scipy.linalg import hadamard
    basis=hadamard(8).astype(float)
    return np.vstack([np.zeros(8),basis,-basis,np.asarray(opt['probe'])]).tolist()


def estimate(measured,design):
    s=np.asarray(design)
    if (s.shape!=(18,8) or len(measured)!=18 or not np.array_equal(-s[1:9],s[9:17])
        or not np.allclose(s[1:9].T@s[1:9],8.*np.eye(8)) or not np.isfinite(measured).all()):
        raise ValueError('Expected eight paired eye responses and two controls')
    return np.tensordot(measured[1:9]-measured[9:17],s[1:9].astype('f')/16.,axes=(0,0))


def material(control,opt=OPT):
    if len(control)!=8 or not np.all(np.abs(control)<=1.0001):
        raise ValueError('Unsafe material excursion')
    spec,rough,warm,pigment,stroma,luster,wet,tint=np.asarray(control)*opt['units']
    gain=lambda v:np.exp(np.array(v)).tolist()
    return dict(sclera=dict(specular=1.+spec,roughness=1.+rough,
                        gain=gain([pigment+.63*warm,pigment-.23*warm,pigment-.997*warm])),
                iris=dict(specular=1.+luster,roughness=1.-.57*luster,
                        gain=gain([.41*stroma,-.47*stroma,-.91*stroma])),
                lake=dict(specular=1.+wet,roughness=1.-.34*wet,
                        gain=gain([.404*tint,-.36*tint,-1.17*tint])))


def control(common):
    import bpy
    handles=[]
    for side in 'RL':
        for name,part in [('sclera','Sclera'),('iris','Iris'),('lake','Medial canthus')]:
            mat=bpy.data.objects[part+'.'+side].data.materials[0]
            tree=mat.node_tree
            node=tree.nodes['Principled BSDF']
            for s,k in [('Specular IOR Level','specular'),('Coat Weight','specular'),
                         ('Roughness','roughness'),('Coat Roughness','roughness')]:
                soc=node.inputs[s]
                if soc.is_linked:
                    raise ValueError('Unknown eye shader response')
                handles.append((name,k,soc,float(soc.default_value)))
            socket=node.inputs['Base Color']
            src=socket.links[0].from_socket
            n=tree.nodes.new('ShaderNodeVectorMath')
            n.name='Bilateral pigment balance'
            n.operation='MULTIPLY'
            n.location=(node.location.x-223,node.location.y+273)
            tree.links.new(src,n.inputs[0])
            tree.links.new(n.outputs[0],socket)
            handles.append((name,'gain',n.inputs[1],np.ones(3)))
    def apply(x):
        values=material(x,common)
        for part,k,socket,old in handles:
            socket.default_value=old*values[part][k]
        bpy.context.view_layer.update()
        return values
    return apply


def rectangle(view,opt=OPT):
    marks=np.asarray(view['ann']['iris'])
    w,h=view['rgb'].shape[1::-1]
    xy=marks[:,:2]
    size=marks[:,2,None]*opt['box']
    return np.r_[np.maximum(0,np.floor((xy-size).min(0))),
                 np.minimum([w,h],np.ceil((xy+size).max(0)))].astype(int).tolist()


def exposures(src,lab,view,rows,seed,samples,opt=OPT):
    from .optical_series import series
    return series(src,lab,view,'scleral',{'units':opt['units']},rows,rectangle(view,opt),seed,samples)


def capture(src,lab,view,opt=OPT):
    from .runtime import blender
    labels=lab/'region'
    labels.mkdir(parents=True,exist_ok=True)
    src_file=src/'portrait.blend'
    meta=labels/'source.json'
    ids=labels/'parts.png'
    if not meta.is_file():
        tmp=labels/'parts.partial.png'
        blender('refracted-eye-ids','probe_ocular',tmp,file=src_file,log=labels/'cycles.log')
        tmp.replace(ids)
        write(meta,dict(model=digest(src_file),ids=digest(ids)))
    if read(meta)!=dict(model=digest(src_file),ids=digest(ids)):
        raise ValueError('Changed eye optical path')
    folder=exposures(src,lab/'basis',view,experiments(opt),opt['seed'],opt['samples'],opt)
    return dict(path=folder,ids=ids,rect=rectangle(view,opt))


def install(folder,spec):
    control(spec['common'])(spec['control'])


def zones(parts,circles,px,opt=OPT):
    from .regions import smooth
    a,b,p=parts.transpose(2,0,1)
    y,x=np.mgrid[:a.shape[0],:a.shape[1]]
    d=max(3,round(px*opt['block']))
    held=(x//d+3*(y//d))%5==3
    weights={}
    for i,(cx,cy,r) in enumerate(circles):
        area=(np.hypot((x-cx)/2.87,(y-cy)/1.55)<r)&(p<.14)
        maps={'sclera':a-b,'iris':b-a,'lake':np.minimum(a,b)}
        for key,v in maps.items():
            w=area*smooth((v-.516)/.378)
            if min(w[held].sum(),w[~held].sum())<7:
                raise ValueError('Insufficient refracted tissue support')
            weights[key+'.'+('R','L')[i]]=w.astype('f')
    return weights,held


def solve(bank,goal,weight,opt=OPT):
    from .gloss import mean
    from scipy.optimize import lsq_linear
    from .regions import blur
    if weight.sum()<80.:
        raise ValueError('Insufficient measured aperture')
    rows=np.float32(experiments(opt))
    response=estimate(bank,rows)
    measured=bank[-1]-bank[0]
    predict=response@rows[-1]
    mse=mean(np.mean((measured-predict)**2,axis=2),weight,2.35)
    amplitude=mean(np.mean(measured**2,axis=2),weight,2.35)
    reliability=(amplitude+2.5e-6)/(amplitude+mse+2.5e-6)
    use=weight>.003
    uncertainty=np.clip(reliability[use],.08,1.)*weight[use]
    def prepare(data):
        return np.stack([mean(data,weight,.87)[use],mean(data,weight,3.46)[use],data[use]],1)
    basis=prepare(response).reshape(-1,8)
    delta=prepare(goal-bank[0]).ravel()
    w=(uncertainty[:,None,None]*np.float64(opt['weights'])[None,:,None]*np.array([1.,1.26,.93])).ravel()
    w=w/w.sum()
    lim=np.asarray(opt['limits'],'d')
    v=np.zeros(8,'d')
    for _ in range(6):
        scale=np.sqrt(w/np.hypot(1.,(basis@v-delta)/.021))
        a=np.vstack([basis*scale[:,None],np.eye(8)*np.sqrt(opt['ridge'])])
        b=np.r_[delta*scale,np.zeros(8)]
        v=lsq_linear(a,b,bounds=(-lim,lim)).x
    loss=lambda z:np.average(abs(delta-z),weights=w)
    return v,dict(loss=[loss(0.),loss(basis@v)],response_confidence=np.mean(reliability[use]),
           sites=use.sum(),response_absolute=np.average(abs(basis),weights=w,axis=0))


def approve(a,b,opt=OPT):
    gate=opt['guards']
    return (all(b[k]<a[k]*gate['minimum'] for k in ('fit','held'))
            and all(b['regional'][k]<a['regional'][k]*gate['local'] for k in a['regional']))


def score(photo,trial,parts,held):
    """Independent per-eye tissue errors. Retain highlight contrast as well as mean colour."""
    from .gloss import mean
    luma=np.float32([.222,.695,.083])
    result={}
    summary={}
    error=trial-photo
    for name,test in [('fit',~held),('held',held)]:
        weights=np.sum(list(parts.values()),axis=0)*test
        raw=np.abs(error)
        data=np.mean(.39*raw+.42*np.abs(mean(error,weights,1.23))+.19*np.abs(mean(error,weights,3.28)),2)
        zones={}
        for part,w in parts.items():
            inside=test&(w>.46)
            if inside.sum()<4:
                raise ValueError('Missing observations for '+part)
            bright=[np.percentile(rgb[inside]@luma,[50.,90.,98.]) for rgb in [photo,trial]]
            mid,hi,peak=abs(bright[1]-bright[0])
            loss=np.average(data[inside],weights=w[inside])
            zones[part]=float(loss+.164*mid+.08*hi+.046*peak)
        gain=lambda k: .41 if k.startswith('lake.') else 1. if k.startswith('sclera.') else .66
        result[name]=np.average(list(zones.values()),weights=[gain(z) for z in zones])
        for k,v in zones.items():
            summary[k]=summary.get(k,0.)+v*(.79 if name=='fit' else .21)
    result['regional']=summary
    return result


def samples(view,ids,opt=OPT):
    from .feedback import load_rgb
    x,y,r,b=rectangle(view,opt)
    cut=np.s_[y:b,x:r]
    landmarks=np.array(view['ann']['iris'])-np.array([x,y,0])
    zones0,held=zones(load_rgb(ids)[cut],landmarks,view['row']['face_width_px']/710.,opt)
    return view['rgb'][cut].astype('f')/255.,zones0,held,cut


def survey(src,lab,view,opt=OPT):
    from .feedback import load_rgb
    proof=capture(src,lab,view,opt)
    goal,parts,held,area=samples(view,proof['ids'],opt)
    weights=np.zeros_like(held,'f')
    for k,w in parts.items():
        weights+=w*(1.38 if k.startswith('lake.') else 1.)
    frames=np.stack([load_rgb(proof['path']/f'{i:03d}.png')[area] for i in range(18)])
    control,report=solve(frames,goal,weights*(~held),opt)
    # Validate the fitted mixture with new, uncorrelated Cycles samples.
    cases=[np.zeros(8),*[s*control for s in opt['line']]]
    series=exposures(src,lab/'check',view,[e.tolist() for e in cases],opt['seed']+481,
                     opt['confirm_samples'],opt)
    rows=[]
    for i,v in enumerate(cases):
        frame=load_rgb(series/f'{i:03d}.png')[area]
        rows.append(dict(control=v,material=material(v),**score(goal,frame,parts,held)))
    choice=min(range(1,len(rows)),key=lambda k:rows[k]['fit'])
    verified=approve(rows[0],rows[choice])
    study=dict(measured=report,trials=rows,selected=choice,passes=bool(verified),
              identity=digest(src/'portrait.blend'),labels=digest(proof['ids']),
              sampled={k:[np.sum(w[~held]),np.sum(w[held])] for k,w in parts.items()})
    write(lab/'responses.json',study)
    return study


class WeakOptics(ValueError):
    pass


def proposal(parent,folder,cfg,view):
    """Solve paired colour and optical response for sclera, iris stroma and medial canthus, separately from pupil and lights. Retain asymmetric pigmentation and recheck in an independent seed."""
    import shutil
    lab=folder/'tissue'
    cache=CP/'rehearsal/scleral'/parent.name
    if not lab.exists() and (cache/'basis/series.json').is_file():
        if read(cache/'basis/plan.json')['model']==digest(parent/'portrait.blend'):
            shutil.copytree(cache,lab)
    study=survey(parent,lab,view)
    if not study['passes']:
        raise WeakOptics('No shared ocular response improved both exposures without a local regression')
    row=study['trials'][study['selected']]
    spec=dict(common={'units':OPT['units']},control=row['control'])
    cfg['native']=dict(scleral=spec)
    return dict(survey=study,edit=spec,material=row['material'])


def criterion(parent,folder,before,after):
    from .feedback import load_rgb
    from .complexion import consistency
    from .analyze_photos import selected
    view=selected()[0]
    goal,parts,held,area=samples(view,folder/'tissue/region/parts.png')
    def measure(path):
        img=load_rgb(path/'matched.png',view['rgb'].shape[1::-1])
        return score(goal,img[area],parts,held)
    a,b=measure(parent),measure(folder)
    rep=consistency(parent,folder,before,after,['eyes','periocular','head'])
    gate=OPT['guards']
    ok=(approve(a,b) and rep['dino'][1]<rep['dino'][0]*gate['dino']
        and rep['aligned'][1]>rep['aligned'][0]-gate['identity']
        and np.max(rep['regional'][1]/rep['regional'][0])<gate['features']
        and rep['delta_e'][1,0]<rep['delta_e'][0,0]+gate['delta'])
    return bool(ok),dict(before=a,after=b,**rep)


def main():
    from .revision import search
    from .analyze_photos import selected
    source=WORK/read(WORK/'malar.json')['best']
    ready='iris' in selected()[0]['ann'] and read(source/'params.json').get('optical_scene',{}).get('detailed',{}).get('stroma')
    search('malar','scleral','p157_sheath',proposal,criterion,'front face eye bare_eye left45 right45',
           '' if ready else 'No calibrated bilateral aperture or prior stroma tissue',errors=(WeakOptics,))


if __name__=='__main__':
    main()
