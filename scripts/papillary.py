"""Assess new regional microstructure at the original optical scale over paired Monte Carlo seeds."""
import numpy as np
import cv2 as cv
from .common import CP,ROOT,read,write,digest
from .regions import blur,inflate,smooth,masks
from .transport import LUMA

OPT=read(ROOT/'configs/mold-probe.json')


def compare(source,candidate,masks,px):
    """Measure RMS contrast, gradient orientation and medium-scale tone in corresponding regions."""
    from .skin_relief import direction
    energy={}
    def local(y):
        f=np.log(.135+np.maximum(y,0.)).astype('f')
        p=[blur(f,px*s) for s in [0.,.79,1.43,2.92,5.63]]
        return np.stack([np.sqrt(.000023+blur((a-b)**2,7.61*px)) for a,b in zip(p,p[1:])],2)
    aim=local(source)
    prediction=local(candidate)
    ratios=prediction/aim
    orientation=np.linalg.norm(direction(source,px)-direction(candidate,px),axis=-1)
    absolute=np.abs(blur((candidate-source).astype('f'),2.34*px))
    valid=np.zeros(source.shape,'f')
    scores={}
    for k,u in masks.items():
        if np.sum(u)<60.:
            continue
        normalized=u/u.sum()
        r=np.sum(normalized[:,:,None]*ratios,axis=(0,1))
        energy[k]=r
        err=np.sum(normalized[:,:,None]*abs(np.log(ratios)),axis=(0,1))
        scores[k]=float(err@[.206,.337,.332,.125]+np.sum(normalized*(.197*orientation+1.94*absolute)))
        valid=np.maximum(valid,u)
    if not scores:
        raise ValueError('No visible skin for microstructure comparison')
    return dict(loss=np.mean(list(scores.values())),regional=scores,ratio=energy,
                broad=np.average(absolute,weights=valid),clipped=np.average(candidate>.986,weights=valid))


def conditions(settings):
    trials=[]
    for seed in settings['seeds']:
        for i,row in enumerate([{}]+settings['rows']):
            trials.append(dict(index=i,seed=seed,reference=i==0,settings=row,path='%d_%02d.png'%(seed,i)))
    return trials


def pool(records):
    results=[]
    for i in sorted({q['index'] for q in records}):
        rows=[r['stats'] for r in records if r['index']==i]
        losses=np.array([r['loss'] for r in rows])
        results.append(dict(index=i,score=losses.mean()+.72*losses.std(),mean=losses.mean(),std=losses.std(),
                     broad=np.mean([r['broad'] for r in rows]),clipped=np.mean([r['clipped'] for r in rows])))
    return results


def decide(table,opt=OPT):
    ref=table[0]
    valid=[r for r in table[1:] if r['clipped']<=ref['clipped']+.0026 and
           r['broad']<=opt['color_guard']*ref['broad']]
    return min(valid or table[1:],key=lambda r:r['score'])['index']


def select_field(folder,surface,previous,options):
    record=folder/'micro_detail.json'
    texture=folder/'micro_normal.png'
    if not (record.is_file() and texture.is_file()):
        return None
    info=read(record)
    if (info['surface']==surface and info['normal_base']==previous and info['controls']==options
             and digest(texture)==info['asset']):
        return info
    return None


def update(cfg,row,path,sha,opt):
    material=cfg['material']
    material['micro']=row['micro']
    material['pores']['strength']*=row['pore']
    material['roughness']*=row['rough']
    material['epidermis']['detail']=dict(map=path,sha=sha,molds=True)
    cfg['quality']=opt['samples']


def targets(view):
    from .reflectance import protected
    from .evaluate import sample_regions
    m=masks(view)
    px=view['row']['face_width_px']/710.
    parts=sample_regions(view)
    invalid=np.maximum.reduce([m[key] for key in ('eyes','frame','lip','brow','nostrils','scalp')])
    guard=1.-blur(inflate(invalid,9.*px),2.4*px)
    guard*=1.-protected(view)
    groups={k:guard*parts[k] for k in ['forehead','nose','cheek_left','cheek_right','periocular']}
    active=np.maximum.reduce(list(groups.values()))
    y,x=np.where(active>.053)
    pad=round(22*px)
    box=[max(0,int(x.min())-pad),max(0,int(y.min())-pad),
         min(active.shape[1],int(x.max())+pad),min(active.shape[0],int(y.max())+pad)]
    a,b,c,d=box
    return {k:t[b:d,a:c] for k,t in groups.items()},box,px


def inspect(view):
    from .feedback import load_rgb
    zones,(a,b,c,d),scale=targets(view)
    src=(view['rgb'][b:d,a:c].astype('f')/255.)@LUMA
    def describe(path):
        y=load_rgb(path,view['rgb'].shape[1::-1])[b:d,a:c]@LUMA
        return compare(src,y,zones,scale)
    return describe


def select(parent,folder,cfg,view,opt=OPT):
    from . import skin_relief as skin
    from .runtime import blender
    base=CP/'21_molds'
    base.mkdir(exist_ok=True,parents=True)
    old=cfg['material']['epidermis']['detail']['sha']
    record=select_field(base,digest(parent/'delta.npy'),old,skin.OPT)
    if record is None:
        record=skin.generate(parent,base,view,cfg,skin.OPT)
    data=folder/'bracket'
    data.mkdir(exist_ok=True,parents=True)
    req=data/'probe.json'
    params=dict(asset=record['asset'],normal=(base/'micro_normal.png').relative_to(CP).as_posix(),
              steps=conditions(opt),source=digest(parent/'portrait.blend'),bounds=targets(view)[1],
              samples=opt['probe_samples'],resolution=opt['resolution'],wh=list(view['rgb'].shape[1::-1]))
    if req.exists() and read(req)!=params:
        raise ValueError('The micro-surface bracket does not match the current capture')
    write(req,params)
    response=data/'status.json'
    if not response.is_file() or any(not (data/r['path']).is_file() for r in params['steps']):
        blender('surface-bracket','probe_mold',data,file=parent/'portrait.blend',log=folder/'bracket.log')
    info=read(response)
    if info['source']!=digest(req):
        raise ValueError('Invalid paired exposure study')
    analyze=inspect(view)
    records=[]
    for row in params['steps']:
        path=data/row['path']
        sha=digest(path)
        if sha!=info['outputs'][path.name]:
            raise ValueError('Changed probe exposure')
        records.append(dict(**row,sha=sha,stats=analyze(path)))
    table=pool(records)
    i=decide(table,opt)
    proposal=opt['rows'][i-1]
    result=dict(index=i,summary=table,conditions=records,selected=proposal,regional_statistics=record['region_stats'],
                normal=params['normal'],sha=record['asset'])
    write(folder/'screen.json',result)
    return result


def proposal(parent,folder,cfg,view):
    """Integrate four sets of measured normal directions to signed high-frequency heights. Synthesize overlapping physical patches with orientations informed by skin contrast. Compare six optical responses twice with common random numbers before committing to a new live material."""
    result=select(parent,folder,cfg,view)
    update(cfg,result['selected'],result['normal'],result['sha'],OPT)
    return dict(settings=result['selected'],profile=result['summary'],selected=result['index'],
            height_rms_um={k:info['height_rms_um'] for k,info in result['regional_statistics'].items()},
            citation=(ROOT/'licenses/Haro-Guenter-Essa.txt').read_text())


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .complexion import consistency
    v=selected()[0]
    analyze=inspect(v)
    a,b=[analyze(f/'matched.png') for f in (parent,folder)]
    result=read(folder/'screen.json')
    old=result['summary'][0]
    best=result['summary'][result['index']]
    controls=(best['score']<old['score']*OPT['strength_guard'] and best['broad']<old['broad']*OPT['color_guard']
              and best['clipped']<old['clipped']+.0026)
    parts=consistency(parent,folder,before,after,list(a['regional']))
    gate=OPT['acceptance']
    ok=(controls and parts['dino'][1]<parts['dino'][0]*gate['patch'] and
        parts['aligned'][1]>parts['aligned'][0]-gate['identity'] and b['loss']<a['loss']*gate['macro']
        and (best['mean']<old['mean'] or b['loss']<a['loss'] or parts['feature_improved']))
    return bool(ok),dict(exposures=[old,best],controls=controls,before=a,current=b,**parts)


if __name__=='__main__':
    import sys
    from .surface_pass import search
    search(sys.modules[__name__],'lashes','microsurface','p88_molds','bare_face face skin eye front left45')
