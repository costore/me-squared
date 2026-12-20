"""Measure stable changes in the dermal frequency band from independent Cycles samples."""
from .common import ROOT,CP,OUT,read,write,digest
from .journal import signature
from . import dermal_relief as d
import numpy as np

PAGE=d.PAGE/'samples'
OPT=read(ROOT/'configs/skin-swatches.json')


def admit(row):
    return (set(row)==set(OPT['criteria']) and
            all(low<=row[k]<=high for k,(low,high) in OPT['criteria'].items()))


def bands(a,b,x,y):
    import cv2 as cv
    pad=OPT['trim']
    if (any(im.ndim!=3 or im.shape!=a.shape or not np.isfinite(im).all() for im in (a,b,x,y))
         or a.shape[2]!=3 or min(a.shape[:2])<2*pad+25):
        raise ValueError('Paired native skin patches required')
    core=np.s_[pad:-pad,pad:-pad]
    Y=np.array([.21,.71,.08])
    def blur(im,sigma):
        return cv.GaussianBlur(im,(0,0),sigma)
    def filter_luma(im):
        z=np.ascontiguousarray(im@Y)
        channels=[blur(z,s)[core] for s in (.63,1.79,5.33,12.45)]
        return channels[0]-channels[1],channels[0]-channels[2],channels[3]
    f,g,h,i=map(filter_luma,(a,b,x,y))
    k=OPT['control_clip']
    clipped=lambda x:np.clip(x,-k,k)
    def power(x,y):
        u,v=clipped(x),clipped(y)
        signal=np.mean(u*v)
        norm=np.sqrt(np.mean(u*u)*np.mean(v*v))
        return float(np.sqrt(max(0,signal))),float(signal/max(1.e-10,norm))
    base=power(f[1],g[1])[0]
    change,coherence=power(h[1]-f[1],i[1]-g[1])
    diff=(x+y-a-b)*.5
    fine=(h[1]+i[1]-f[1]-g[1])*.5
    v=dict(change=change,coherent=coherence,ratio=power(h[1],i[1])[0]/max(.08,base),
       coarse=float(np.mean(abs((h[2]+i[2]-f[2]-g[2])*.5))),
       high=power(h[0]-f[0],i[0]-g[0])[0],tail=float(np.percentile(abs(fine),99.8)),
       dark=float(np.mean(fine<-7.)),mean=float(np.max(abs(diff[core].mean((0,1),dtype='d')))))
    return v


def score(row):
    return float(abs(np.log(max(.01,row['change'])/OPT['target']))+.41*(1.-row['coherent'])+
         .038*row['coarse']+.15*row['mean']+.17*abs(np.log(max(.05,row['ratio'])/OPT['contrast'][1])))


def paired(before,after):
    return (len(before)==len(after)==2 and before[0]['exposure']!=before[1]['exposure']
            and all(im[k]==before[0][k] for im in [*before,*after]
                 for k in ('engine','camera','size','crop','spp'))
            and all(a['exposure']==b['exposure'] for a,b in zip(before,after)))


def qualify(rows,minimum):
    return (sum(map(admit,rows.values()))>=minimum and
            all(row[k]<=OPT['criteria'][k][1] for row in rows.values()
                for k in ('mean','tail','dark','coarse','change','high')))


def worker(key):
    return digest(ROOT/'scripts'/(key+'.py'))


def manifest(folder,name,plan):
    doc=folder/(name+'.json')
    if not doc.is_file():
        write(doc,plan)
    if read(doc)!=plan:
        raise ValueError('Exposure contract mismatch')
    return doc


def prepare(label,controls,atlas,source=OUT/'digital_human.blend'):
    from .runtime import blender
    from .production_batches import on
    change=(dict(atlas=atlas,keys=OPT['sockets'],controls=controls) if controls else None)
    plan=dict(input=digest(source),change=change,worker=worker('probe_skin_swatches'),version=OPT['version'])
    folder=CP/'rehearsal'/'surface'/(label+'-'+signature(None,plan,[])[:14])
    doc=manifest(folder,'design',plan)
    if change is None:
        return folder,source,plan
    result=folder/'saved.json'
    if not result.is_file():
        with on('CPU'):
            blender('Install dermal study '+label,'probe_skin_swatches','setup',doc,
                    file=source,log=folder/'blend.log')
    model=folder/'portrait.blend'
    if read(result)['input']!=digest(doc) or read(result)['sha']!=digest(model):
        raise ValueError('Altered skin')
    return folder,model,plan


def capture(label,controls,atlas,stage,config,source=OUT/'digital_human.blend'):
    from .runtime import blender
    from .production_batches import on
    from PIL import Image
    base,model,plan=prepare(label,controls,atlas,source)
    settings=dict(model=digest(model),worker=plan['worker'],change=plan['change'],
             setup=config,renderer=worker('render'),camera=worker('probe_iris_flash'))
    root=base/(stage+'-'+signature(None,settings,[])[:12])
    doc=manifest(root,'setup',settings)
    def records(key):
        return [root/(key+'-'+str(i)+'.json') for i in config['seeds']]
    if not all(p.is_file() for k in config['sites'] for p in records(k)):
        with on('CPU'):
            blender('Native skin '+stage+' '+label,'probe_skin_swatches','capture',doc,
                  file=model,log=root/'cycles.log')
    shots={}
    for key,(view,x,y,r,b) in config['sites'].items():
        shots[key]=[]
        for seed,path in zip(config['seeds'],records(key),strict=True):
            row=read(path)
            file=ROOT/row['path']
            if (row['input']!=digest(doc) or file.parent!=root or row['sha']!=digest(file)
              or row['spp']!=config['spp'] or row['exposure']!=seed or row['engine']!='CPU' or
              row['crop']!=[x,y,r,b] or row['size']!=([3071,4096] if view=='reference' else [4096,2662])):
                raise ValueError('Unregistered sample')
            with Image.open(file) as im:
                if im.size!=(r-x,b-y):
                    raise ValueError('Wrong development geometry')
            shots[key].append(row)
    return dict(exposures=shots,model=model.relative_to(ROOT).as_posix(),sha=settings['model'],
           plan=doc.relative_to(ROOT).as_posix(),receipt=digest(doc))


def exposure(item):
    import cv2 as cv
    file=ROOT/item['path']
    if digest(file)!=item['sha']:
        raise ValueError('Changed patch')
    im=cv.imread(str(file),-1)
    if im.dtype!=np.uint16:
        raise ValueError('Unexpected transfer')
    return im[:,:,::-1].astype('f')/257.


def batch(stage,profiles,atlas,folder=PAGE,source=OUT/'digital_human.blend',config=None,minimum=None):
    series,rows,accepted={},{},[]
    setup=config or OPT[stage]
    if minimum is None:
        minimum=1 if stage=='pilot' else OPT['min_retest']
    for label,params in {'control':None,**profiles}.items():
        series[label]=run=capture(label,params,atlas,stage,setup,source)
        if label=='control':
            continue
        patches={}
        for key,after in run['exposures'].items():
            before=series['control']['exposures'][key]
            if not paired(before,after):
                raise ValueError('Camera drift')
            patches[key]=row=bands(*map(exposure,[*before,*after]))
            print(stage,label,key,*[f'{k}={v:.3f}' for k,v in row.items()],admit(row),flush=True)
        passed=qualify(patches,minimum)
        rows[label]=dict(passed=passed,sites=patches,score=float(np.mean(list(map(score,patches.values())))))
        if passed:
            accepted.append(label)
        write((ROOT/run['plan']).with_name('meter.json'),rows[label])
    accepted.sort(key=lambda k:rows[k]['score'])
    verdict=dict(original=digest(source),runs=series,criteria=OPT['criteria'],profiles=profiles,
          checked=rows,order=accepted,script=digest(__file__),setup=setup,minimum=minimum)
    write(folder/(stage+'.json'),verdict)
    return verdict


def screen(profiles=OPT['profiles'],folder=PAGE):
    atlas=d.reference()
    pilot=batch('pilot',profiles,atlas,folder)
    candidates={k:profiles[k] for k in pilot['order'][:OPT['finalists']]}
    verdict=dict(pilot=digest(folder/'pilot.json'),retest=None,winner=None)
    if candidates:
        checked=batch('retest',candidates,atlas,folder)
        verdict.update(retest=digest(folder/'retest.json'),winner=next(iter(checked['order']),None))
    write(folder/'decision.json',verdict)
    print('Synthetic microstructure',verdict,flush=True)
    return verdict


if __name__=='__main__':
    screen()
