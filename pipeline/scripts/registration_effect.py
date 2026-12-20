"""Separate a change in SFace cosine into RGB and landmark-alignment effects.

Every feature is extracted from an actual local frame. Only the five anchors
provided to alignCrop vary. This diagnostic never chooses the release.
"""
import argparse
import numpy as np
import cv2 as cv
from . import stability,crop_repeat
from .common import ROOT,CP,REPORT,MODELS,read,write,digest


def decompose(values):
    # Rows index the photographed pixels, columns the measured points.
    m=np.array(values,'d')
    if m.shape!=(2,2) or not np.isfinite(m).all() or (abs(m)>1.+1.e-8).any():
        raise ValueError('Expected four bounded cosine measurements')
    # Average both replacement orders. Neither detector is a reference.
    pixels=float((m[1]-m[0]).mean())
    alignment=float((m[:,1]-m[:,0]).mean())
    total=float(m[1,1]-m[0,0])
    if abs(total-alignment-pixels)>1.e-12:
        raise ArithmeticError('Registration discrepancy')
    return dict(pixels=pixels,alignment=alignment,total=total,matrix=m.tolist())


def summarize(rows,minimum):
    ids={v['index'] for v in rows}
    if len(ids)!=len(rows) or len(ids)<minimum:
        raise ValueError('Insufficient matched registration samples')
    values={k:stability.describe([row[k] for row in rows]) for k in ('pixels','alignment','total','anchors')}
    for k in ('shared','landmark'):
        values[k+'_change']=stability.describe([v[k][1]-v[k][0] for v in rows])
    return dict(common=len(rows),**values)


def embed(image,pts,model):
    p=pts[:,:2]
    anchors=p[[468,473,1,61,291]]
    box=np.r_[p.min(0),np.ptp(p,axis=0),anchors.reshape(-1)].astype('f')
    aligned=model.alignCrop(cv.cvtColor(image,cv.COLOR_RGB2BGR),box)
    f=model.feature(aligned).ravel().copy().astype(float)
    return f/np.linalg.norm(f)


def row(key,recognizer,images,pts,reference,p0):
    from .evaluate import landmarks_error
    v=[[float(reference@embed(x,y,recognizer)) for y in pts] for x in images]
    shared=[float(reference@embed(x,p0,recognizer)) for x in images]
    obs=[float(landmarks_error(p0,y)['mean_px']) for y in pts]
    ids=[468,473,1,61,291]
    anchors=float(np.linalg.norm(pts[0][ids,:2]-pts[1][ids,:2],axis=1).mean())
    return dict(index=key,**decompose(v),shared=shared,landmark=obs,anchors=anchors)


def measure(view,paths,records,folder):
    from .analyze_photos import detector
    from .common import _plain
    import json
    if len(paths)!=2 or len(set(paths))!=2 or len(records)!=2:
        raise ValueError('Two independent model captures required')
    cv.setNumThreads(3)
    reference=view['rgb']
    images=[cv.cvtColor(cv.resize(cv.imread(str(p),cv.IMREAD_COLOR),reference.shape[1::-1],
                    interpolation=cv.INTER_AREA),cv.COLOR_BGR2RGB) for p in paths]
    recognizer=cv.FaceRecognizerSF.create(str(MODELS/'face_recognition_sface_2021dec.onnx'),'')
    def report(f):
        return {'file':str(f.relative_to(ROOT)),'sha':digest(f)}
    spec=dict(pixels=[report(p) for p in paths],photo=view['row']['sha256'],
                landmarks=[report(p/'render_points.npy') for p in records],
                panels=dict(standard=stability.OPT,extra=crop_repeat.design()),
                weights={k:digest(MODELS/k) for k in ('face_landmarker.task','face_recognition_sface_2021dec.onnx')})
    destination=folder/'experiment.json'
    normal=[np.load(p/'render_points.npy',allow_pickle=False) for p in records]
    fixed=row(0,recognizer,images,normal,embed(reference,view['pts'],recognizer),view['pts'])
    for i,p in enumerate(records):
        score=read(p/'metrics.json')
        if (abs(score['identity_cosine']-fixed['matrix'][i][i])>2.e-6 or
              abs(score['render_landmarks']['mean_px']-fixed['landmark'][i])>1.e-5):
            raise ValueError('The reported image and registered feature vectors disagree')
    results=dict(configuration=spec,fixed=fixed,experiments={})
    with detector() as model:
        for group,opt in spec['panels'].items():
            packets=[stability.observe(image,model,recognizer,opt) for image in [reference,*images]]
            match=sorted(set.intersection(*(set(q[0]) for q in packets)))
            if group=='extra':
                common=set(match)
                match=[k for k in match if (k^1) in common]
            rows=[]
            for i in match:
                points=[p[0][i] for p in packets]
                panel=row(i,recognizer,images,points[1:],packets[0][1][i],points[0])
                for j,q in enumerate(packets[1:]):
                    if abs(panel['matrix'][j][j]-float(packets[0][1][i]@q[1][i]))>2.e-6:
                        raise ValueError('Mismatch with the standard feature measurement')
                rows.append(panel)
            summary=summarize(rows,opt['minimum'])
            results['experiments'][group]=dict(summary=summary,rows=rows)
            print(group,len(match),'delta | pixels | alignment | same photo anchors',
                  *(round(summary[k]['median'],6) for k in ('total','pixels','alignment','shared_change')),flush=True)
    result=json.loads(json.dumps(results,default=_plain))
    if destination.exists():
        if result!=read(destination):
            raise ValueError('Changed registration measurement at '+str(destination))
    else:
        write(destination,result)
    return result


def load_pair(a,b,size):
    from .analyze_photos import selected
    import re
    if (not all(re.fullmatch(r'p\d+_[a-z_0-9]+',k) for k in [a,b]) or a==b
             or size not in ('native','plate') or not CP.is_relative_to(ROOT/'checkpoints/rehearsal')):
        raise ValueError('Expected two registered frames in a separate trial')
    areas=[CP/'feedback'/k for k in (a,b)]
    captures=[d/'portrait.blend' for d in areas]
    if size=='plate':
        from .study_fork import locked
        from .cross_scale import sensor
        area=CP/'rehearsal/response'
        paths=[sensor(k,area,False)[0] for k in (a,b)]
        locked([read(p.with_suffix('.json')) for p in paths])
        folders=[area/k for k in (a,b)]
        if any(read(d/'origin.json')['capture']!=digest(f) for f,d in zip(captures,folders)):
            raise ValueError('Missing registered response')
    else:
        from .feedback import verify_round
        for d in areas:
            verify_round(d)
        folders=areas
        paths=[d/'matched.png' for d in folders]
    return measure(selected()[0],paths,folders,REPORT/'registration'/(a+'__'+b)/size)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('before')
    cli.add_argument('after')
    cli.add_argument('size',choices=['native','plate','both'])
    args=cli.parse_args()
    for grid in (['native','plate'] if args.size=='both' else [args.size]):
        fixed=load_pair(args.before,args.after,grid)['fixed']
        print(grid,'Fixed',fixed,flush=True)
