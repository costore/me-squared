"""Independently verify the winning macro with native 4K exposures."""
from . import iris_clarity as ic,iris_flash as m,pupil_registration as pr,alt_stills
from .common import ROOT,OUT,read,write,digest
import cv2 as cv
import numpy as np

PAGE=ic.PAGE
OPTION=OUT/'options/macro'


def winner(doc,pilot,held):
    key=doc['winner']
    if key is None or m.best(pilot['measures'],held['measures'])!=key:
        raise ValueError('No confirmed eye-light adjustment')
    first,last=[k['measures'][key]['receipt'] for k in [pilot,held]]
    if first['source']!=last['source'] or first['levels']!=last['levels'] or first['levels']!=doc['levels']:
        raise ValueError('The recorded trial changed')
    return last


def prepare():
    doc=read(PAGE/'verdict.json')
    if any(digest(PAGE/(name+'.json'))!=doc[key] for key,name in
          [('pilot','traced-pilot'),('held','traced-held'),('screen','screen')]):
        raise ValueError('Invalid source')
    measure=[read(PAGE/('traced-'+stage+'.json')) for stage in ('pilot','held')]
    lamp=winner(doc,*measure)
    for r in measure:
        x=r['measures'][doc['winner']]
        if (not ic.admit(r['baseline'],x) or digest(ROOT/x['receipt']['image'])!=x['receipt']['sha']
            or digest(ROOT/r['control']['image'])!=r['control']['sha']):
            raise ValueError('Changed test or control')
    model=ROOT/lamp['model']
    root,shots=alt_stills.proof(model,lamp['source'],['eye'],model.parent)
    return model,root


def proof():
    cv.setNumThreads(3)
    model,root=prepare()
    _,camera=m.camera()
    bounds=ic.OPT['crop']
    x,y,r,t=bounds
    masks=m.roi(camera,bounds)
    w=pr.OPT['sensor'][0]
    part=pr.mask(pr.evidence(),w,bounds)
    origin=read(m.PAGE/'transport.json')['origin']
    if origin!=m.reference():
        raise ValueError('Wrong eye')
    def read_patch(folder):
        img=m.rgb16(folder/'renders/eye.png')
        return img[y:t,x:r].copy(),img
    before,first=read_patch(OUT)
    after,last=read_patch(root)
    base=ic.evaluate(before,before,masks,part,origin,w)
    current=ic.evaluate(before,after,masks,part,origin,w)
    approved=ic.admit(base,current)
    record=dict(source=digest(PAGE/'verdict.json'),root=root.relative_to(ROOT),model=model.relative_to(ROOT),
        plates=digest(root/'plates.json'),reference=origin,control=base,trial=current,approved=approved,
        global_mae=255.*float(cv.absdiff(first,last).mean()),bounds=bounds,mask=digest(pr.PAGE/'projection.json'))
    write(root/'macro.json',record)
    write(PAGE/'macro.json',record)
    print('Fixed 4K:',base['score'],current['score'],'detail',current['detail'],'band',current['ring'],
         'chroma',current['skin'],'pupil',current['pupil'],'approved',approved,flush=True)
    if approved:
        alt_stills.publish(OPTION,model,'digital_human_eye.blend',root,record)
    return record


if __name__=='__main__':
    proof()
