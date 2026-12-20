"""Inspect both sides of the optical transition, including new edges inside the fold."""
from .common import ROOT,OUT,read,write,digest
from . import plica_light as p
from .journal import signature
import numpy as np

OPT=read(ROOT/'configs/contact-film.json')
PAGE=p.PAGE/'contact'


def profile(image,points,box,scale,side):
    import cv2 as cv
    if (image.shape!=(box[3]-box[1],box[2]-box[0],3) or
            len(points)<32 or side not in ('R','L') or not np.isfinite(image).all()):
        raise ValueError('Missing fold')
    x=np.arange(*OPT['edge_range'])
    offset=np.column_stack((x*(1 if side=='R' else -1),np.zeros_like(x)))
    xy=((np.asarray(points)[:,None,:]+.5+offset[None])*scale-.5-np.array(box[:2])).astype('f')
    if (xy.min()<1. or (np.array(image.shape[1::-1])-xy).min()<1.):
        raise ValueError('Missing inside margin')
    scan=cv.remap(image.astype('f'),xy,None,cv.INTER_LINEAR)
    smooth=cv.GaussianBlur(scan,(0,0),1.1,sigmaY=3.25)
    left,right=OPT['far']
    a=smooth[:,abs(x-left)<=3].mean(1)
    b=smooth[:,abs(x-right)<=3].mean(1)
    mag=lambda v:np.sqrt((v*v)@np.array([.26,.51,.23]))
    region=(x>=OPT['test_range'][0])&(x<=OPT['test_range'][1])
    g=mag((smooth[:,2:]-smooth[:,:-2])*.5)[:,region[1:-1]]
    # A second derivative highlights artefacts translated away from the nominal crossing.
    curvature=mag(smooth[:,2:]+smooth[:,:-2]-2.*smooth[:,1:-1])[:,region[1:-1]]
    line=smooth[:,region]@np.array([.2126,.7152,.0722])
    ends=np.stack([a,b],axis=1)@np.array([.2126,.7152,.0722])
    below=np.maximum(0.,ends.min(1)-line.min(1))
    above=np.maximum(0.,line.max(1)-ends.max(1))
    band=lambda v:float(.56*np.median(v)+.44*np.quantile(v,.83))
    return dict(peak=band(g.max(1)),bend=band(curvature.max(1)),trough=band(below),rise=band(above),
                span=band(mag(a-b)),slope_rms=band(np.sqrt(np.mean(g*g,axis=1))),
                average=(smooth.mean(0)@np.array([.2126,.7152,.0722])).tolist())


def evaluate(base,new):
    lim=OPT['limits']
    ratio=lambda k:new[k]/max(1.e-6,base[k])
    tests={k:ratio(k)<lim[k] for k in ['peak','bend']}
    for k in ['trough','rise']:
        tests[k]=new[k]<=base[k]+lim[k]
    tests['span']=lim['span'][0]<ratio('span')<lim['span'][1]
    score=(.68*ratio('peak')+.22*ratio('bend')+.07*(new['trough']-base['trough'])+
           .16*ratio('slope_rms')+.31*abs(1.-ratio('span')))
    return dict(passage=all(tests.values()),checks=tests,score=float(score),
           peak=ratio('peak'),bend=ratio('bend'),dip=new['trough']-base['trough'])


def extract(frame):
    import cv2 as cv
    if digest(ROOT/frame['frame'])!=frame['image']:
        raise ValueError('Unverified colour')
    pixels=cv.imread(str(ROOT/frame['frame']),-1)
    if pixels.dtype!=np.uint16:
        raise ValueError('Unexpected dynamic range')
    return pixels[:,:,::-1].astype('f')/257.


def response(a,b,projection,side):
    if (a['engine']!=b['engine'] or a['scale']!=b['scale'] or a['box']!=b['box']):
        raise ValueError('Unpaired rays')
    return rate(extract(a),extract(b),projection,side,a['box'],a['scale'])


def rate(old,new,projection,side,box,scale):
    x,y=[profile(im,projection['contact'],box,scale,side) for im in (old,new)]
    decision=evaluate(x,y)
    protected=p.compare(old,new,projection['contact'],scale,box)
    return dict(before=x,after=y,decision=decision,protected=protected,
        passed=decision['passage'] and protected['ok'])


def build(root,rig,key,settings):
    from .runtime import blender
    from .production_batches import on
    recipe=dict(key=key,input=rig['input'],profile=settings,worker=rig['worker'],
          solver=digest(ROOT/'scripts/probe_contact_film.py'),registration=digest(root/'contacts.json'))
    folder=root/'contact'/(key+'-'+signature(None,recipe,[])[:10])
    doc=folder/'settings.json'
    if not doc.is_file():
        write(doc,recipe)
    if read(doc)!=recipe:
        raise ValueError('Treatment mismatch')
    result=folder/'saved.json'
    if not result.is_file():
        with on('CPU'):
            blender('Tangent contact '+key,'probe_contact_film',doc,file=ROOT/rig['source'],log=folder/'setup.log')
    model=folder/'portrait.blend'
    record=read(result)
    if record['input']!=digest(doc) or digest(model)!=record['sha']:
        raise ValueError('Unregistered tissue model')
    return model,record


def take(stage,series,folder=PAGE):
    from .production_batches import on
    from . import plica_review
    root,recipe,views=p.discover()
    analysis,frames={},{}
    with on('CPU'):
        for label in ['control',OPT['control'],*series]:
            if label in p.OPT['profiles']:
                model,claim=p.build(label,root,recipe)
            else:
                model,claim=build(root,recipe,label,series[label])
            captures={}
            for side in p.OPT[stage]['eyes']:
                shot=p.expose(model,claim,views[side],side,stage,'CPU')
                captures[side]=shot
                if label=='control':
                    continue
                row=response(frames['control'][side],shot,views[side],side)
                analysis.setdefault(label,{})[side]=row
                write((ROOT/shot['frame']).parent/'tangent.json',row)
                tr=row['decision']
                print(stage,label,side,round(tr['peak'],3),round(tr['dip'],2),round(tr['score'],3),
                     round(row['protected']['delta']['span'],3),row['passed'],flush=True)
            frames[label]=captures
    kept=[k for k in series if all(v['passed'] for v in analysis[k].values())]
    kept.sort(key=lambda k:np.mean([v['decision']['score'] for v in analysis[k].values()]))
    output=dict(rig=digest(root/'rig.json'),original=digest(plica_review.PAGE/'decision.json'),
             views=frames,measure=analysis,accepted=kept,settings=OPT,profiles=series)
    write(folder/(stage+'.json'),output)
    return output


def study(profiles=OPT['profiles'],folder=PAGE):
    pilot=take('pilot',profiles,folder)
    decision=dict(pilot=digest(folder/'pilot.json'),held=None,winner=None)
    names=pilot['accepted'][:OPT['finalists']]
    if names:
        final=take('held',{k:profiles[k] for k in names},folder)
        decision.update(held=digest(folder/'held.json'),winner=next(iter(final['accepted']),None))
    write(folder/'decision.json',decision)
    print('Transition',decision,flush=True)
    return decision


if __name__=='__main__':
    study()
