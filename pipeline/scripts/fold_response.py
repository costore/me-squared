"""Retain observed contrast in the lower lid where a direct error update softened the simulated skin."""
import numpy as np
import cv2 as cv
from .common import ROOT,CP,digest,read,write
from . import lid_pigment as lids, response_field as rf, lid_film as film, pigment_delta as pigments
from .palpebral import map_data
from .transport import LUMA
from .regions import blur
from .raster import sample

WORK=CP/'feedback'
OPT={**lids.OPT,**read(ROOT/'configs/fold-response.json')}


def lower(data,eligible):
    if data['zone'].shape[-1]!=3 or np.any((data['zone']>0).sum(2)>1):
        raise ValueError('Expected three disjoint eye regions')
    zone=data['zone'][:,:,2:3].copy()
    area=zone[:,:,0]
    weight=data['trace']*eligible
    guard=np.minimum(data['guard'],cv.dilate(area,np.ones((7,7),'u1')))
    return dict(data,area=area,zone=zone,trace=weight,guard=guard,
                weight=weight*sample(area,data['sites']))


def field(ctx,update,ridge,step,opt=OPT):
    gain,keep=step
    if not (0.<=keep<=opt['retention_limit'] and 0.<=gain<=3.):
        raise ValueError('Excessive retained normal contrast')
    return film.balance(ctx,update+ridge*keep,gain,opt['limit'],opt)


def chart(src,view):
    """Reuse the signed Cycles controls, with no writes into a previous experiment."""
    from .codec_prior import BASE
    from .evaluate import sample_regions
    from .feedback import load_rgb
    p=WORK/'p198_lids'
    root=lids.source()
    if p.name==read(WORK/'lid_pigment.json')['best'] or not (p/'changes.json').is_file():
        raise rf.Unavailable('No earlier unselected lower-lid measurement to refine')
    prev=read(p/'changes.json')
    if (not prev.get('updates',{}).get('selection',[0])[-1] or not (src/'optics.npz').exists()
        or not (root/'optics.npz').exists() or any(digest(src/k)!=digest(root/k)
                                        for k in ('optics.npz','delta.npy','roughness.png'))):
        raise rf.Unavailable('No compatible lower-lid response')
    path=p/'calibration'
    inputs=read(path/'coordinates.json')
    d=read(path/'derivative.json')
    spec=inputs['spec']
    prior=read(BASE/'prior.json')
    if (spec['source']!=root.name or spec['photo']!=view['row']['sha256'] or spec['photo']!=prior['photo']
        or not prior['active'] or digest(BASE/'guidance.npz')!=prior['sha'] or
        spec['settings']!=dict(lids.OPT,zones=['periocular']) or spec['pigment']!=digest(root/'albedo.png')
        or digest(path/'coordinates.npz')!=inputs['sha'] or inputs['sha']!=d['spec']['domain']
        or digest(path/'derivative.npz')!=d['sha'] or digest(path/'tissue.png')!=d['spec']['tissue']
        or digest(path/'signed.json')!=d['spec']['inputs'] or d!=prev['updates']['chart']):
        raise ValueError('Unverified lower orbital calibration')
    with np.load(path/'coordinates.npz') as f:
        ctx=dict(f)
    with np.load(path/'derivative.npz') as f:
        ctx['delta']=f['transfer']
    x,y,r,t=ctx['box']
    a=np.s_[y:t,x:r]
    px=view['row']['face_width_px']/710.
    center=np.array([view['pts'][1,0]-x,view['pts'][168,1]-y])+np.asarray(lids.OPT['axis_px'])*px
    tags=sample_regions(view)
    safe=(tags['skin']&~tags['glasses']&~tags['eyes']&~tags['brows'])[a]
    ctx['zone']=lids.divide(ctx['area'],safe,center,px)
    encoded=np.rint(ctx['zone']*255.).astype('u1')
    if not np.array_equal(cv.imread(str(path/'tissue.png'))[:,:,::-1],encoded):
        raise ValueError('The eye tissue was measured on a different surface')
    eligible=np.ones(len(ctx['index']),bool)
    if digest(src/'albedo.png')!=spec['pigment']:
        eligible=lids.unchanged(map_data(root/'albedo.png'),map_data(src/'albedo.png'),ctx['index'])
    ctx.update(px=px,guard=ctx['guard']*safe)
    ctx=lower(ctx,eligible)
    if np.average(eligible,weights=sample(ctx['area'],ctx['sites']))<.94:
        raise rf.Unavailable('The earlier upper-lid correction overlaps the affected skin')
    with np.load(BASE/'guidance.npz') as f:
        luma,estimate=f['luma'][a],f['guide'][a]
    codec=read(path/'eye-codec.json')
    if codec['inputs']!=prior['sha'] or not codec['checks'][-1]['active']:
        raise rf.Unavailable('No independently measured lower-lid compression reduction')
    truth=np.log(np.maximum(.045,view['rgb'][a].astype('f')@LUMA/255.))
    goal=truth+lids.OPT['restore_fraction']*np.log(np.maximum(.045,estimate)/np.maximum(.045,luma))
    ctx.update(truth=truth,goal=goal,excitation=rf.excitation(ctx,lids.OPT)*ctx['guard'],
               fitted=np.log(np.maximum(.045,load_rgb(src/'matched.png')[a]@LUMA)),
               measured=digest(path/'derivative.json'))
    return ctx


def merge(base,current,delta):
    if base.shape!=current.shape or current.shape!=delta.shape or base.ndim!=3:
        raise ValueError('Incompatible eye atlases')
    active=np.any(delta!=base,axis=2)
    first=np.any(current!=base,axis=2).astype('u1')
    if np.any(active & (cv.dilate(first,np.ones((5,5),'u1'))>0)):
        raise rf.Unavailable('Upper and lower pigment corrections touch')
    result=current.copy()
    result[active]=delta[active]
    return result


def directions(ctx,opt=OPT):
    fitted=ctx['fitted']
    prior=ctx['goal']
    goal=prior+opt['camera_gain']*(prior-blur(prior,ctx['px']*opt['camera_radius']))
    signals=(goal-fitted,fitted-blur(fitted,ctx['px']*opt['ridge_radius']))
    result=[]
    for data in signals:
        response,stats=rf.recover(ctx['excitation'],ctx['delta'],data,ctx['guard'],ctx['px'],opt)
        result.append(response)
    return result,stats


def create(src,folder,ctx,opt=OPT):
    from .generate_textures import png
    path=folder/'trial-set.json'
    provenance=dict(model=digest(src/'portrait.blend'),measured=ctx['measured'],settings=opt)
    if path.is_file():
        prior=read(path)
        if prior['inputs']!=provenance:
            raise ValueError('Changed under-eye controls')
        for entry in prior['trials']:
            film.validate(src,entry)
        return prior['trials']
    original=map_data(src/'albedo.png')
    textures=[dict(folder=str(src.relative_to(CP)),channels={})]
    signals,summary=directions(ctx,opt)
    for i,step in enumerate(opt['steps'][1:],1):
        root=folder/'variants'/f'{i:02d}'
        change=field(ctx,*signals,step,opt)
        out=rf.project(original,ctx['weight'],ctx,change,1.,opt['limit'])
        stats=pigments.export(src,root,'albedo',out)
        textures.append(dict(folder=str(root.relative_to(CP)),channels=dict(albedo=stats)))
    png(folder/'directions.png',.5+np.vstack([ctx['area']*v/(2.*opt['limit']) for v in signals]))
    write(path,dict(inputs=provenance,summary=summary,trials=textures))
    return textures


def study(src,folder,view,opt=OPT):
    from .feedback import load_rgb
    from .generate_textures import png
    ctx=chart(src,view)
    trials=create(src,folder,ctx,opt)
    path=pigments.capture(src,folder/'search',view,trials,ctx['box'].tolist(),opt['trial_seed'],
                         opt['samples'],conditions=((False,False),))
    x,y,r,t=ctx['box']
    frames=[load_rgb(path/f'{k:03d}.png')[y:t,x:r] for k in range(len(trials))]
    values=[rf.evaluate(ctx,v,opt) for v in frames]
    indices=rf.select(values,opt)
    for k,row in enumerate(values):
        print('Under-eye',k,[[round(v[j],6) for j in ['residual','spectral','contrast']]
                                for v in row[0].values()],flush=True)
    print('First decision',indices,flush=True)
    png(folder/'study.png',np.vstack([view['rgb'][y:t,x:r].astype('f')/255.,*frames]))
    choice=folder/'choice.json'
    write(choice,dict(rows=values,initial=indices,measurement=digest(path/'series.json'),
                      trial_set=digest(folder/'trial-set.json')))
    result=dict(verified=False,source=digest(choice),selected=indices)
    if any(indices):
        report=rf.confirm(src,folder,view,ctx,indices,opt)
        result.update(proof=report)
        if report['accepted']==indices:
            rig=film.portrait(src,folder/'studio',view,[trials[0],report['trial']],ctx,opt)
            result.update(verified=rig['rows'][0]['passed'],studio=rig,trial=report['trial'])
            print('Different lamp',rig['rows'],flush=True)
    write(folder/'solution.json',result)
    return result


def proposal(parent,folder,cfg,view):
    """Use the measured response to preserve band energy under the eyes. Apply only disjoint texels and require a fresh pair, 4K repeat, independent lamp and whole portrait to agree."""
    src=WORK/read(WORK/'lid_pigment.json')['best']
    if any(digest(parent/f)!=digest(src/f) for f in ('delta.npy','roughness.png')):
        raise rf.Unavailable('Different parent geometry or roughness')
    lab=folder/'diagnostic'/src.name
    result=study(src,lab,view)
    if not result['verified']:
        raise rf.Unavailable('No energy-preserving lower-lid change qualified')
    trial=result['trial']
    film.validate(src,trial)
    if digest(parent/'albedo.png')!=digest(src/'albedo.png'):
        merged=merge(*[map_data(p/'albedo.png') for p in [src,parent,CP/trial['folder']]])
        dest=folder/'registered'
        modified=pigments.export(parent,dest,'albedo',merged)
        trial=dict(folder=str(dest.relative_to(CP)),channels=dict(albedo=modified))
    proof=pigments.adopt(folder,parent,'albedo',trial)
    cfg['native']=dict(fold_response=dict(channels=dict(albedo=proof)))
    return dict(selection=result['selected'],strength=OPT['steps'][result['selected'][0]],origin=src.name,
              evidence=digest(lab/'solution.json'),source=digest(WORK/'p198_lids/changes.json'),
              note='Contrast prior from one photograph, not measured microgeometry.')


def criterion(parent,folder,before,after):
    from .feedback import load_rgb
    from .complexion import consistency
    from .analyze_photos import selected
    edit=read(folder/'changes.json')['updates']
    lab=folder/'diagnostic'/edit['origin']
    result=read(lab/'solution.json')
    spec=read(folder/'prepared.json')['statistics']['channels']['albedo']
    if (not result['verified'] or result['source']!=digest(lab/'choice.json')
        or edit['source']!=digest(WORK/'p198_lids/changes.json')
        or edit['evidence']!=digest(lab/'solution.json') or spec['sha']!=digest(folder/'albedo.png')
        or spec['source']!=digest(parent/'albedo.png')):
        raise ValueError('Unregistered under-eye material')
    ctx=chart(parent,selected()[0])
    x,y,r,t=ctx['box']
    patches=[rf.evaluate(ctx,load_rgb(p/'matched.png')[y:t,x:r],OPT)[0] for p in [parent,folder]]
    passed={key:rf.improvement(patches[0][key],patches[1][key],OPT) for key in ['search','second']}
    diff=consistency(parent,folder,before,after,['periocular','eyes','skin','brows','glasses'])
    gate=OPT['gate']
    valid=(all(passed.values()) and diff['dino'][1]<=diff['dino'][0]*gate['dino']
          and diff['aligned'][1]>=diff['aligned'][0]-gate['aligned']
          and (diff['delta_e'][1,0]-diff['delta_e'][0,0])<OPT['guard_skin']
          and (diff['delta_e'][1,1]-diff['delta_e'][0,1])<OPT['guard_eyes']
          and np.all(diff['regional'][1,:2]<=diff['regional'][0,:2]*OPT['guard_feature']))
    return bool(valid),dict(qualified=passed,patches=patches,seams=spec['seams'],**diff)


def main():
    from .native_pass import perform
    return perform('lid_film','fold_response','p200_fold',proposal,criterion,
           'front eye face skin bare_face left45 right45',rf.Unavailable)


if __name__=='__main__':
    main()
