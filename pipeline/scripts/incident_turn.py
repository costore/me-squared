"""Review predicted HDR orientations on independent meter points and full Cycles exposures."""
from . import incident_aim as a,incident_light as il
from .common import ROOT,OUT,CP,read,write,digest
from .journal import signature
import numpy as np


def light(room,proposal):
    R=a.Rotation.from_euler('xyz',proposal['angles']).as_matrix()
    if (not np.allclose(R,a.rotations()[proposal['id']],rtol=0,atol=2.e-7)
        or not a.OPT['metalimit'][0]<=proposal['gain']<=a.OPT['metalimit'][1]
        or len(proposal['tint'])!=3 or not all(abs(x-1)<=a.OPT['balance'] for x in proposal['tint'])):
        raise ValueError('Unregistered orientation or intensity')
    return dict(**a.wt.OPT['rooms'][room],gain=proposal['gain'],tint=proposal['tint'],
                yaw=0.,rotation=R.tolist(),angles=proposal['angles'])


def select(record,keys):
    if not keys or not set(keys)<=record.keys():
        raise ValueError('Incomplete angular trials')
    return min(keys,key=lambda k:(record[k]['observed']['fit'],k))


def capture(lab,key,stage,lamp,reason,settings,script='probe_incident_turn'):
    from .runtime import blender
    doc=read(OUT/'edit.json')
    shape=read(CP/'03_relief/fit.json')['cameras'][0]
    sign=lambda name:digest(ROOT/'scripts'/(name+'.py'))
    plan=dict(source=doc['sha'],worker=sign(script),hardware=digest(il.PROBE),change=reason,
        setup=sign('probe_incident_turn'),original=sign('probe_ambient_portrait'),name=key,
        response=doc['camera_response']['effective'],size=[shape['width'],shape['height']],
        stage=stage,settings=settings,light=lamp,calibration=digest(il.INDEX/'calibration.json'))
    directory=lab/stage/(key+'-'+signature(None,plan,[])[:12])
    def expose(work):
        target=work/'recipe.json'
        if not target.exists():
            write(target,plan)
        if read(target)!=plan:
            raise ValueError('Changed angular trial')
        receipt=work/'exposure.json'
        if not receipt.exists():
            blender('Orientation '+stage+' '+key,script,target,file=OUT/doc['file'],log=work/'cycles.log')
        checked=read(receipt)
        if (not checked['reopened'] or checked['source']!=digest(target)
              or checked['model']!=digest(work/'portrait.blend') or checked['image']!=digest(work/'matched.png')
              or checked['meta']!=digest(work/'matched.json') or checked['device']!='CPU'):
            raise ValueError('Modified trial, render, or mismatched device')
    return il.clear_exposure(directory,expose)


def course():
    import cv2 as cv
    cv.setNumThreads(2)
    source,root,_=a.probes()
    path=a.PAGE/'direction.json'
    data=read(path) if path.exists() else a.survey()
    if (data['orientation']!=a.OPT or data['worker']!=digest(ROOT/'scripts/incident_aim.py')
        or data['geometry']!=digest(source/'points.npz') or data['rays']!=digest(root/'directions.npz')
        or data['screen']!=digest(il.INDEX/'screen.json')):
        raise ValueError('Angular probe is not current')
    def run(k,stage,proposal):
        work=capture(root/'angles',k,stage,proposal,digest(path),a.OPT[stage])
        return il.inspect(work,source)
    variants={}
    options={}
    for room,rec in data['rooms'].items():
        if digest(ROOT/data['folder']/(room+'.npz'))!=rec['measurement']['sha']:
            raise ValueError('Stale orientation ranking')
        keys=[]
        for q in rec['candidates']:
            k=room+'_%04d'%q['id']
            options[k]=light(room,q)
            keys.append(k)
        variants[room]=keys
    if len(options)<a.OPT['sweep_min']:
        raise ValueError('Insufficient coverage')
    pilots={k:run(k,'pilot',illum) for k,illum in dict(control=None,**options).items()}
    write(a.PAGE/'pilots.json',pilots)
    chosen=[select(pilots,keys) for keys in variants.values()]
    response={'control':run('control','held',None)}
    for k in chosen:
        response[k]=run(k,'held',options[k])
        response[k+'_wb']=run(k+'_wb','held',il.corrected(pilots[k]))
    preferred=[k for k,trial in response.items() if il.better(response['control']['observed'],trial['observed'])]
    doc=dict(source=digest(path),pilot=digest(a.PAGE/'pilots.json'),chosen=chosen,passed=preferred,held=response)
    write(a.PAGE/'held.json',doc)
    print('Complete tilted room trial',chosen,preferred)
    return doc


if __name__=='__main__':
    course()
