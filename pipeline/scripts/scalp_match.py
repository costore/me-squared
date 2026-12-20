"""Protect the appearance of a short haircut when fitting its backlit silhouette."""
import os,tempfile
import numpy as np
import cv2 as cv
from .common import read,write,ROOT,CACHE,REPORT,CP,digest
from .feedback import WORK,load_rgb
from .regions import blur,smooth
from .finesse import GuideFailure
from . import crown_fit as crown,appearance_metrics as features

OPT=read(ROOT/'configs/scalp-match.json')


def separate(rgb,mask,px):
    """Only observations from training sites may enter recognition and colour selection."""
    w=mask.astype('f')
    valid=rgb*w[...,None]
    den=np.maximum(blur(w,5.1*px),.0001)
    return np.where(mask[...,None],rgb,blur(valid,5.1*px)/den[...,None]).astype('f')


def cost(a,b):
    def ratio(key):
        return b['fit'][key]/max(1.e-6,a['fit'][key])
    return (.57*ratio('score')+.18*ratio('edge')+.24*ratio('profile')+
            1.91*b['distance']/a['distance']+.94*b['color']/max(.1,a['color']))


def choose(items,opt=OPT):
    ref=items[0]
    ids=[0]+[i for i,v in enumerate(items[1:],1) if v['safe'] and
        v['distance']<ref['distance']*opt['max_structure_loss'] and
        v['color']<ref['color']+opt['max_color_increase'] and v['fit']['score']<ref['fit']['score']]
    return min(ids,key=lambda i:cost(ref,items[i]))


def adjust(base,target,active,opt):
    """Trim and bend the existing stubble. Reweight coverage separately from shaft pigment."""
    p,r,c=base
    q,s,t=target
    amount,scale,tone,width,spread=opt
    vis=smooth(active/.132)
    # Keep the bright scatter solved in the earlier study only where it
    # has support. Variation follows the original per-root calibre.
    factor=np.clip((r.max(1)/np.median(r.max(1)))-1.,-.86,.86)
    growth=(1.+vis*(width+spread*factor))
    points=p+(q-p)*(vis*amount)[:,None,None]
    radius=(r+(s-r)*(vis*scale)[:,None])*growth[:,None]
    radius=np.minimum(np.maximum(r,crown.OPT['cut_mm']),np.maximum(radius,r*.32))
    pigment=c+(t-c)*vis*tone
    return points,radius,np.clip(pigment,.0,1.)


def assess(view,source,series,files,safe,opt=OPT,full=False):
    """DINOv2 compares only the measured scalp crop against the corresponding masked crop."""
    from .evaluate import sample_regions
    features.prepare_weights(features.OPT)
    job=read(source/'survey.json')
    x,y,c,d=job['box']
    crop=np.s_[y:d,x:c]
    area=sample_regions(view)['hair'][crop].astype('f')
    data=np.load(source/'visible.npz')
    edge=data['edge']
    train=~data['held']
    px=view['row']['face_width_px']/710.
    active=(area>.0)|(edge>.36)
    valid=active&train
    if valid.sum()<200:
        raise GuideFailure('Insufficient visible hair')
    zones=dict(hair=area*train)
    rect=(0,0,c-x,d-y)
    keep=train
    if full:
        active,maps=features.selected_face(view)
        rect=features.frame(active,features.OPT['padding'])
        keep=np.ones(active.shape,bool)
        keep[crop]=train
        zones=dict(hair=maps['hair']*keep)
    sizes=opt['scales']
    series.mkdir(exist_ok=True,parents=True)
    network=dict(features.OPT,count=len(files),sizes=sizes)
    raw=view['rgb'].astype('f')/255.
    goal=raw[crop]
    labs=cv.cvtColor(goal,cv.COLOR_RGB2LAB)
    masks={}
    results=[]
    inspect=crown.reader(source,view)
    with tempfile.TemporaryDirectory(prefix='scalp-features-',dir=CACHE) as tmp:
        work=type(source)(tmp)
        write(work/'settings.json',network)
        for index,image in enumerate([None]+files):
            photo=load_rgb(image,job['wh']) if index else raw
            obs=photo[crop]
            held_free=separate(photo if full else obs,keep,px)
            if index:
                color=np.linalg.norm(cv.cvtColor(obs,cv.COLOR_RGB2LAB)-labs,axis=-1)
                results.append(dict(**inspect(image),color=np.average(color,weights=area*train),
                    safe=bool(safe[index-1]),image=digest(image)))
            for size in sizes:
                masked,maps=features.aperture(held_free,active,zones,rect,size,network['stride'])
                masks[size]=maps['hair']
                np.save(work/f'{size}_{index}.npy',masked)
        dev=os.getenv('PORTRAIT_DEVICE',read(REPORT/'environment.json')['render']['cycles'])
        features.infer(work,series,dev)
        for i,values in enumerate(results,1):
            rows=[]
            for size in sizes:
                heat=np.load(work/f'{size}_{i}_distance.npy')
                if not np.isfinite(heat).all():
                    raise ValueError('Undefined perceptual loss')
                score=np.average(heat,axis=0,weights=network['gain'])
                rows.append(np.average(score,weights=masks[size]))
            values.update(scales=rows,distance=np.mean(rows))
            values['cost']=cost(results[0],values)
            print('Scalp',i-1,*[round(q,5) for q in [values['fit']['score'],values['held']['score'],
                 values['distance'],values['color'],values['cost']]],flush=True)
        write(series/'features.json',dict(results=results,scales=sizes,network=read(work/'inference.json'),
                selected=choose(results,opt)))
    return results


def admissible(a,b,opt=OPT):
    gate=opt['acceptance']
    return bool(b['safe'] and crown.winner(a,b) and
          b['distance']<a['distance']*gate['features'] and b['color']<a['color']+gate['color']
          and b['held']['profile']<a['held']['profile']*gate['profile']
          and b['held']['edge']<a['held']['edge']*gate['edge'])


def prior():
    source=WORK/'p138_taper/outline'
    if not (source/'regional.npz').exists() or not (source/'solver.json').exists():
        raise GuideFailure('No calibrated scalp sweep')
    return source


def recipes(parent,folder,opt=OPT):
    from .anchor import seat
    from .surface_contact import Surface
    from .coverage import read_hair
    source=prior()
    survey=read(source/'survey.json')
    cfg=read(parent/'params.json')
    p,r=read_hair(parent,'scalp')
    c=np.load(CP/cfg['optical_scene']['filament']['scalp']['file'])
    for file,sha in [('regional.npz',read(source/'solver.json')['solution']),
                ('00.npz',survey['steps'][0]['sha']),('visible.npz',survey['support'])]:
        if digest(source/file)!=sha:
            raise ValueError('Unverified prior '+file)
    with np.load(source/'00.npz') as base:
        if any(b.shape!=base[k].shape or not np.allclose(b,base[k],atol=.000015) for k,b in zip('prc',[p,r,c])):
            raise GuideFailure('Scalp has already been modified')
    with np.load(source/'regional.npz') as f:
        target=tuple(f[k] for k in 'prc')
    vis=np.load(source/'visible.npz')['active']
    skin=Surface.surface(CP/cfg['material']['bake_dir'])
    roots=read(ROOT/'configs/anchor.json')['scalp']
    folder.mkdir(exist_ok=True,parents=True)
    entries=[dict(crown.archive(folder,0,[p,r,c]),safe=True)]
    for i,action in enumerate(opt['candidates'],1):
        v,t,a=adjust((p,r,c),target,vis,action)
        v,report=seat(v,skin,*roots,5)
        entries.append(dict(crown.archive(folder,i,[v,t,a]),safe=bool(crown.attachment(p,v,report)),
                         controls=action,roots=report))
    out=dict(scene=digest(parent/'portrait.blend'),wh=survey['wh'],box=[0,0,*survey['wh']],
           samples=opt['probe_samples'],seed=opt['seed'],steps=entries,settings=opt,
           prior=digest(source/'regional.npz'))
    write(folder/'survey.json',out)
    return out


def trial(parent,folder,view,opt=OPT):
    from .runtime import blender
    path=folder/'survey.json'
    source=prior()
    request=read(path) if path.is_file() else recipes(parent,folder,opt)
    if (request['settings']!=opt or request['scene']!=digest(parent/'portrait.blend') or
            request['prior']!=digest(source/'regional.npz')):
        raise ValueError('Changed scalp prior')
    report=folder/'observed.json'
    if not report.is_file():
        blender('Taper in context','probe_crown',folder,file=parent/'portrait.blend',log=folder/'cycles.log')
    actual=read(report)
    files=[folder/('%02d.png'%row['index']) for row in request['steps']]
    if digest(path)!=actual['plan'] or [digest(f) for f in files]!=actual['sha']:
        raise ValueError('Incorrect scalp trial')
    folder2=folder/'features'
    info=folder2/'features.json'
    if not info.exists():
        assess(view,source,folder2,files,[row['safe'] for row in request['steps']],opt,full=True)
    results=read(info)['results']
    if [r['image'] for r in results]!=actual['sha']:
        raise ValueError('Changed scalp comparison')
    choice=choose(results,opt)
    msg=dict(selected=choice,settings=request['steps'][choice],
             kept=admissible(results[0],results[choice],opt),before=results[0],after=results[choice])
    write(folder/'selection.json',msg)
    return msg


def proposal(parent,folder,cfg,view):
    """Validate the visible hairline against the entire head. Separate shaft thickness, brightness, length and taper. Choose on the training region, require unseen margins to improve and rerender with the original camera."""
    from .lash_fit import revise
    study=folder/'whole'
    opts=trial(parent,study,view)
    if not opts['selected'] or not opts['kept']:
        raise GuideFailure('Hair appearance did not improve in context')
    path=study/('%02d.npz'%opts['selected'])
    if opts['settings']['sha']!=digest(path):
        raise ValueError('Changed scalp material')
    def apply(key,p,r):
        if key!='scalp':
            return p,r,{}
        with np.load(path) as f:
            if f['p'].shape!=p.shape:
                raise ValueError('Changed follicle count')
            output=folder/'scalp.npy'
            np.save(output,f['c'])
            cfg['optical_scene']['filament'][key].update(file=str(output.relative_to(CP)),sha=digest(output))
            return f['p'],f['r'],opts['settings']
    cfg['quality']=OPT['samples']
    return dict(**revise(parent,folder,cfg,apply),parameters=OPT,selection=opts['selected'],
           matched=digest(study/'features/features.json'),resolution='Measured crops use shared training data. Independently rendered with a separate seed.')


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .complexion import consistency
    current=consistency(parent,folder,before,after,['hair'])
    reader=crown.reader(prior(),selected()[0])
    def stats(i,p):
        return dict(**reader(p/'matched.png'),color=current['delta_e'][i,0],
                    distance=current['regional'][i,0],safe=True)
    a,b=stats(0,parent),stats(1,folder)
    passed=read(folder/'whole/selection.json')['kept']
    g=OPT['acceptance']
    ok=(passed and admissible(a,b) and current['dino'][1]<current['dino'][0]*g['dino']
                 and current['aligned'][1]>current['aligned'][0]-g['identity'])
    return bool(ok),dict(**current,checks=[a,b],preflight=passed)


if __name__=='__main__':
    import sys
    from .surface_pass import search
    reason=''
    source=read(WORK/'crown_fit.json')
    if source['initial']!=source['best']:
        reason='First scalp taper retained'
    elif not (WORK/'p138_taper/outline/selection.json').is_file():
        reason='No previously calibrated shaft profiles'
    search(sys.modules[__name__],'wire_profile','scalp_match','p140_texture',
           'front left45 right45 right90 left90 back',reason,errors=(GuideFailure,))
