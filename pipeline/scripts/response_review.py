"""Offline comparison of native and 4K camera responses, including a separate replay."""
import math
import os
import json
from pathlib import Path
from .common import DATA,ROOT,CP,REPORT,read,write,digest
from . import capture_review as cr,cross_scale as xs,response_sync as response

CAMERA='camera_matrix position_m lens_mm focus_m dof resolution samples threshold seed transform source eye scene bits'.split()


def fixed(frames):
    """All fields except gamma and exposure are invariant, including across replay branches."""
    if len(frames)<2:
        raise ValueError('Missing original or corrected reference')
    cam={k:frames[0][k] for k in CAMERA}
    if (cam['eye']!='Camera • reference' or cam['scene']!='02 • Photo match' or
            max(cam['resolution'])<4096 or cam['bits']!=16 or cam['transform']!='Standard' or
            any(any(row[k]!=v for k,v in cam.items()) for row in frames[1:])):
        raise ValueError('Changed calibrated camera, output size, sampling or color transform')
    return cam


def pair(old,new,declared):
    fixed([old,new])
    if (not response.aligned(declared,new,new)
          or not all(math.isclose(old[k],declared['stored'][k],abs_tol=2.e-6) for k in response.PAIRED)
          or not math.isclose(old['exposure'],new['exposure'],abs_tol=2.e-6)):
        raise ValueError('The compared gamma values do not match the recorded and live scenes')
    return dict(gamma_delta=new['gamma']-old['gamma'],exposure=new['exposure'],
                stored=old['gamma'],effective=new['gamma'])


def delta(a,b):
    if a.keys()!=b.keys() or not all(math.isfinite(q) for row in (a,b) for q in row.values()):
        raise ValueError('Different metrics or nonfinite measurement')
    return {k:b[k]-a[k] for k in a if k!='pairs'}


def checked(folder,native,source,corrected):
    """Check original and repeat artifacts against their respective source, never by name alone."""
    from .assembly import EDIT
    from .delivery import shots,check_plate
    from .plates import request
    result=read(folder/'origin.json')
    meta=read(folder/'scene/edit.json')
    scene=folder/'scene'/EDIT
    published=digest(scene)
    settings=next(s for _,k,s in shots() if k=='reference')
    image=folder/'renders/reference.png'
    if (result['version']!=native.name or result['settings']!=settings or result['source']!=published
        or result['capture']!=source or meta['version']!=native.name or meta['sha']!=published
        or meta['origin']['parent']!=source or meta['origin']['publisher']!=digest(ROOT/'scripts/publish.py')
        or not any(line.startswith('ASSET_OK') for line in meta['verified'])):
        raise ValueError('Unrelated scene from '+native.name)
    frame=check_plate(image,request(scene,'reference',settings['edge'],settings['samples'],
                     settings['maximum'],settings['margin']),native.name)
    audit=read(folder/'assessment.json')
    stats=read(folder/'metrics.json')
    if (audit!=dict(frame=frame['sha256'],evaluation=digest(folder/'metrics.json'),
         visual=digest(folder/'comparison.png'),proof=digest(image.with_suffix('.json')))
         or not stats['render_landmarks'] or stats['render_size']!=frame['resolution']):
        raise ValueError('Changed evaluation or visual proof')
    if corrected:
        fit=read(native/'params.json')['camera']
        if (not response.verified(meta,fit)
                or not response.aligned(meta['camera_response'],fit,frame)):
            raise ValueError('Changed effective response')
    return frame,stats,meta,dict(sha=published,frame=frame['sha256'],device=frame['device'],
                      audit=digest(folder/'assessment.json'),source=source,
                      scene=str(scene.relative_to(ROOT)),image=str(image.relative_to(ROOT)))


def readings(data):
    return dict(cosine=data['identity_cosine'],landmark=data['render_landmarks']['mean_px'],
        nose=data['render_landmarks']['nose_px'],eye=data['render_landmarks']['eye_px'],
        mouth=data['render_landmarks']['lip_px'],outline=data['render_landmarks']['oval_mean_px'],
        regions={k:{m:q[m] for m in ('delta_e76','ssim','luma_photo','luma_render',
                 'contrast_photo','contrast_render','detail_photo','detail_render')}
                 for k,q in data['regions'].items()})


def identity_check(docs):
    keys=('settings','photo','weights')
    if len(docs)<2 or any(row[k]!=docs[0][k] for row in docs[1:] for k in keys):
        raise ValueError('Different comparator, photo or sensitivity test')
    return {k:docs[0][k] for k in keys}


def run(groups,dst,build=False):
    """Provide the three measurements separately and combine only native and synchronized results."""
    from .feedback import verify_round
    views=['native','original','corrected']
    paths={k:{} for k in views}
    metrics={k:{} for k in views}
    proof={}
    shots=[]
    parameters=[]
    for key,(native,old,new) in groups.items():
        if not read(native/'changes.json')['accepted']:
            raise ValueError('Ineligible photo capture')
        source=digest(native/'portrait.blend')
        values=verify_round(native)
        fit=read(native/'params.json')['camera']
        parameters.append([fit[k] for k in ('shift_x','shift_y','zoom')])
        paths['native'][key]=native/'matched.png'
        metrics['native'][key]=values
        a,sa,_,before=checked(old,native,source,False)
        b,sb,now,after=checked(new,native,source,True)
        for name,place,stat in [('original',old,sa),('corrected',new,sb)]:
            paths[name][key]=place/'renders/reference.png'
            metrics[name][key]=stat
        shots.extend([a,b])
        proof[key]=dict(version=native.name,response=pair(a,b,now['camera_response']),
                   native=dict(sha=source,frame=digest(native/'matched.png'),image=str(paths['native'][key].relative_to(ROOT)),
                               scene=str((native/'portrait.blend').relative_to(ROOT))),
                   original=before,corrected=after)
        print('Checked source, sensor and two 4K exposures',key,flush=True)
    cam=fixed(shots)
    if any(x!=parameters[0] for x in parameters):
        raise ValueError('Unmatched image-plane correction')
    keys=list(groups)
    scores={}
    evidence={}
    packets={}
    docs=[]
    for name in views:
        base=dst/name
        scores[name],evidence[name]=cr.measurements(paths[name],base,build,metrics[name])
        control=read(base/'transforms/stability.json')
        packets[name]=xs.packet(keys,scores[name],control)
        docs.append(control['spec'])
    selector=cr.rank(scores['native'])['best']
    ranked=xs.consensus(selector,packets['native'],packets['corrected'])
    changes={k:delta(scores['original'][k],scores['corrected'][k]) for k in keys}
    stats={name:{key:readings(q) for key,q in v.items()} for name,v in metrics.items()}
    report=dict(order=keys,camera=cam,photo=identity_check(docs),parameters=parameters[0],
         scores=scores,source=proof,measurements=stats,changes=changes,evidence=evidence,
         combined=ranked,scope='同一张照片的重复测量。复跑沿用同一张照片，无法判断真实侧脸或独立身份泛化。'
            '两次 4K 输出使用相同的物理相机和采样设置，个别分块使用 CPU。原始版本只用于比较。')
    form=dst/'comparison.json'
    if build and not form.is_file():
        write(form,report)
    if report!=read(form):
        raise ValueError('Different side study metadata')
    for k in keys:
        row=scores['corrected'][k]
        print(k,'SFace',row['identity'],'MP',row['landmark'],'skin',row['skin'],
              'blocked',ranked['relative'][k]['blocked'],flush=True)
    print('Combined',ranked['best'],ranked['pairs'],ranked['equivalent'],flush=True)
    return report


def inputs(settings,root=ROOT):
    tag=settings['id']
    if not tag.isidentifier():
        raise ValueError('Unsafe local study id')
    result={}
    for name,row in settings['groups'].items():
        if (not name.isidentifier() or len(row)!=3
               or any(Path(p).is_absolute() or '..' in Path(p).parts for p in row)):
            raise ValueError('Invalid branch description')
        paths=[(root/p).resolve() for p in row]
        if (len({p.name for p in paths})!=1 or len(set(paths))!=3
                or any(not p.is_relative_to(root/'checkpoints') for p in paths)):
            raise ValueError('Invalid study input paths')
        result[name]=paths
    if len(result)<2:
        raise ValueError('A comparison requires at least two captures')
    return result


def main():
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--build',action='store_true')
    p.add_argument('--config',type=Path,default=ROOT/'configs/response-review.json')
    args=p.parse_args()
    settings=read(args.config)
    groups=inputs(settings)
    dst=CP/'rehearsal/branch-review'/settings['id']
    run(groups,dst,args.build)


if __name__=='__main__':
    main()
