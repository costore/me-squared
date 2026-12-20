"""Guarded transfer from a measured relief response to a packed static portrait."""
import numpy as np
from . import mentum as m
from .common import ROOT,CP,read,write,digest


class Unresolved(ValueError):
    pass


def confirm(lab,coef,opt=m.OPT):
    seeds={read(lab/'chart/plate.json')['seed']}
    for name in ('screen','verify'):
        item=read(lab/(name+'.json'))
        proof=lab/item['plate']/'plate.json'
        if digest(proof)!=item['sha']:
            raise ValueError('No registered plate for the relief decision')
        seed=read(proof)['seed']
        if seed in seeds:
            raise ValueError('No independent repeat for chin relief')
        seeds.add(seed)
        scores=item['scores']
        result=m.assess(scores,opt)
        idx=item['index']
        if (not result['accepted'] or result['index']!=idx or not item['accepted']
             or len(scores)!=len(item['trials']) or any(item['trials'][0])
             or not np.array_equal(item['trials'][idx],coef)
             or (name=='verify' and len(scores)!=2)):
            return False
    return True


def attach(key,p,surface,cam,coef,opt=m.OPT):
    from .anchor import seat
    params=read(ROOT/'configs/anchor.json')
    basis,rays=m.field(p[:,0],cam,None,opt)
    motion=m.pose(basis,rays,coef,opt)
    ids=np.flatnonzero(np.linalg.norm(motion,axis=1)>1.e-5)
    if not len(ids):
        return p,None
    if key not in ('beard','vellus'):
        raise ValueError('The chin deformation reached '+key)
    q=p.copy()
    guess=p[ids]+motion[ids,None,:].astype('f')
    v,proof=seat(guess,surface,*params[key],params['repeat']+4)
    if proof['after']['unattached'] or proof['after']['submerged_tips']:
        raise Unresolved('No stable contact with the transported chin surface')
    q[ids]=v
    proof.update(count=len(ids),transport_mm=float(np.linalg.norm(motion[ids],axis=1).max()))
    return q,proof


def promote(control,revised,before,after,opt=m.OPT):
    gate=opt['promotion']
    return bool(m.improved(control,revised,opt)
                and after['identity_cosine'] is not None
                and after['identity_cosine']>=before['identity_cosine']-gate['identity_drop']
                and after['render_landmarks']['mean_px']<=before['render_landmarks']['mean_px']+gate['landmarks_px']
                and all(after['regions'][k]['delta_e76']<=before['regions'][k]['delta_e76']+gate[k]
                        for k in ['skin','beard']))


def proposal(parent,folder,cfg,view):
    """Fit submillimetre chin relief along camera rays. Keep mouth and silhouette fixed, transfer paired sculpt heights, rebake both detail channels and reseat the affected roots."""
    from .registered_variant import apply
    from .transfer_relief import verify
    from .generate_textures import load_level
    from .lash_fit import revise
    from .anchor import Contact
    lab=folder/'depth'
    record=m.study(parent,view,lab)
    coef=np.asarray(record['vector_mm'])
    if not record['ok'] or not confirm(lab,coef):
        raise Unresolved('The depth response was not independently confirmed')
    base=load_level(0,1)[0]
    p,q,skin,cam=m.cage(parent)
    if not np.allclose(base+np.load(parent/'delta.npy'),p,atol=1.e-5):
        raise ValueError('Wrong portrait surface')
    shift=m.pose(*m.field(p,cam,skin),coef)
    safety=m.check_displacement(p,q,cam,shift)
    before=CP/cfg['material']['bake_dir']
    status=apply(parent,folder,cfg,base,p+shift)
    latest=CP/cfg['material']['bake_dir']
    provenance=verify(before,latest,folder/'delta.npy')
    surface=Contact.surface(latest)
    def update(key,p,r):
        q,proof=attach(key,p,surface,cam,coef)
        return q,r,proof
    hairs=revise(parent,folder,cfg,update)
    if set(hairs['diagnostics'])!={'beard','vellus'}:
        raise Unresolved('Incomplete chin attachment inventory')
    spec=dict(high=cfg['material']['bake_dir'],parent=parent.name,strands=cfg['hair_variant'],
             decision=digest(lab/'decision.json'),safety=safety,coefficient=coef.tolist())
    cfg['native']=dict(chin_variant=spec)
    return dict(edit=spec,registered=status,history=provenance,roots=hairs['diagnostics'])


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .feedback import load_rgb
    from .transport import LUMA
    view=selected()[0]
    rect,w,h=m.region(view)
    a,b,c,d=rect
    px=view['row']['face_width_px']/710.
    goal=view['rgb'][b:d,a:c].astype('f')/255.@LUMA
    pair=[m.measure(goal,load_rgb(p/'matched.png')[b:d,a:c]@LUMA,w,h,px) for p in [parent,folder]]
    passed=promote(*pair,before,after)
    return passed,dict(camera_local=pair,promoted=passed,mesh=read(folder/'chin_geometry.json'))


def run(name='p217_chin',source='p216_curve'):
    from . import native_pass,revision
    from .analyze_photos import selected
    parent=CP/'feedback'/source
    folder=CP/'feedback'/name
    native_pass.prepare(parent,folder,'chin_variant',proposal,selected()[0])
    views=['front','left45','right45','left90','right90','face','eye']
    return revision.trial(parent,name,proposal,criterion,views)


def recorded(folder,parent,vals,stage,cam=None):
    """Re-open the panel, including each held photograph crop without rerendering."""
    spec=read(folder/'plan.json')
    proof=read(folder/'verification.json')
    meta=read(folder/'plate.json')
    if (spec['version']!=parent.name or spec['scene']!=digest(parent/'portrait.blend') or
            spec['variants']!=digest(folder/'probes.npz') or not proof['restored'] or proof['groom']!=5 or
            meta['plan']!=digest(folder/'plan.json') or meta['measured']!=digest(folder/'verification.json') or
            proof['plan']!=meta['plan'] or len(proof['images'])!=len(vals)
            or not np.allclose(spec['study']['coefficients'],vals,atol=1.e-9,rtol=1.e-7)
            or meta['seed']!=m.OPT[stage]['seed'] or spec['samples']!=m.OPT[stage]['samples']
            or cam and any(meta[k]!=cam[k] for k in ('matrix','lens'))):
        raise ValueError('Wrong relief plates or altered camera')
    devices=set()
    for i,sha in enumerate(proof['images']):
        row=read(folder/f'{i:02d}.json')
        if row['plan']!=meta['plan'] or row['image']!=sha or sha!=digest(folder/f'{i:02d}.png'):
            raise ValueError('Changed depth calibration frame')
        devices.add(row['device'])
    if len(devices)!=1:
        raise ValueError('Inconsistent backends during chin measurement')
    return meta


def audit(parent,folder):
    from .analyze_photos import selected
    from .transfer_relief import verify
    from .transport import LUMA
    lab=folder/'depth'
    proposal=read(lab/'decision.json')
    cfg=read(folder/'params.json')
    spec=cfg['native']['chin_variant']
    coef=np.asarray(spec['coefficient'])
    updates=read(folder/'changes.json')['updates']
    if (not proposal['ok'] or proposal['vector_mm']!=spec['coefficient']
           or not confirm(lab,coef) or proposal['source']!=digest(parent/'portrait.blend')
           or spec['decision']!=digest(lab/'decision.json') or spec!=updates['edit']
           or proposal['fit']!=digest(lab/'inversion.json')
           or proposal['screen']!=digest(lab/'screen.json')
           or proposal['verification']!=digest(lab/'verify.json')):
        raise ValueError('No confirmed relief estimate')
    view=selected()[0]
    (a,b,c,d),w,h=m.region(view)
    crop=np.s_[b:d,a:c]
    goal=view['rgb'][crop].astype('f')/255.@LUMA
    px=view['row']['face_width_px']/710.
    chart=m.chart(len(m.OPT['centres_mm']),m.OPT['epsilon_mm'])
    origin=lab/'chart'
    if (origin/'cpu/plate.json').exists():
        origin=origin/'cpu'
    if read(lab/'inversion.json')['source']!=digest(origin/'plate.json'):
        raise ValueError('Incorrect signed observations for the relief inversion')
    cam=recorded(origin,parent,chart,'chart')
    values,_=m.proposals(parent,goal,m.frames(origin,len(chart),crop),w*(~h),px)
    for name,t in [('screen',values),('verify',values[[0,proposal['index']]])]:
        doc=read(lab/(name+'.json'))
        path=lab/doc['plate']
        recorded(path,parent,t,name,cam)
        scores=[m.measure(goal,image,w,h,px) for image in m.frames(path,len(t),crop)]
        chosen=m.assess(scores)
        if (not chosen['accepted'] or chosen['index']!=doc['index'] or
                any(abs(x[key][k]-y[key][k])>1.e-6 for x,y in zip(scores,doc['scores'],strict=True)
                    for key in x for k in x[key])):
            raise ValueError('Different decision for the relief estimate')
    p,q,skin,model=m.cage(parent)
    shift=m.pose(*m.field(p,model,skin),coef)
    proof=m.check_displacement(p,q,model,shift)
    old=CP/read(parent/'params.json')['material']['bake_dir']
    high=CP/cfg['material']['bake_dir']
    if (updates['history']!=verify(old,high,folder/'delta.npy')
           or read(folder/'prepared.json')['audit']!=digest(folder/'chin_geometry.json')
           or not np.allclose(m.cage(folder)[0]-p,shift,atol=2.e-5)):
        raise ValueError('Actual geometry differs from confirmed surface correction')
    return dict(displacement=proof,protected_heights=True,calibration=len(chart),choice=proposal['index'])


def stage():
    from .native_selection import build
    return build('curved_trim','chin_variant',217,'chin',
              'mentum probe_head probe_mentum registered_variant transfer_relief lash_fit anchor '
              'generate_textures mesh_audit cheek_silhouette build_skin_material camera',
              ['mentum','anchor'],criterion,audit)


def main():
    from .native_pass import perform
    return perform('curved_trim','chin_variant','p217_chin',proposal,criterion,
                   'front left45 right45 left90 right90 face eye',Unresolved)


if __name__=='__main__':
    main()
