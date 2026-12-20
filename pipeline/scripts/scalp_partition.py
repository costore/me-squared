"""Separate scalp pigment, angular scattering and short hair occlusion at the temple."""
import numpy as np
from .common import ROOT,CP,read,write,digest
from . import falloff as f
OPT={**f.OPT,**read(ROOT/'configs/scalp-partition.json')}
WORK=CP/'feedback'


def blend(offset,height,trust,opt=OPT):
    from .regions import smooth
    if not (offset.shape==height.shape==trust.shape):
        raise ValueError('Mismatched surface registration')
    low,high=opt['hidden']
    w=(1.-smooth((trust-low)/(high-low)))*smooth((offset+51.)/8.)*smooth((8.-offset)/11.)
    w*=smooth((height-40.)/9.)*smooth((94.-height)/12.)
    w*=np.exp(-.5*((height-opt['centre_mm'])/opt['spread_mm'])**2)
    return np.column_stack([w*a*np.exp(-.5*((offset-t)/width)**2) for t,width,a in opt['zones']])


def pigment(weights,choice,old):
    delta=weights@np.asarray(choice)
    if delta.ndim!=1 or old.ndim!=2 or len(delta)!=len(old):
        raise ValueError('Unregistered scalp pigment')
    return np.clip(old+np.clip(delta[:,None],-.052,.052),0.,1.)


def split(bare,dressed):
    if len(bare)!=len(dressed) or len(bare)<8:
        raise ValueError('Mismatched optical profiles')
    j=int(np.argmax(np.maximum.accumulate(dressed)-dressed))
    i=int(np.argmax(dressed[:j+1]))
    combined=dressed[i]-dressed[j]
    skin=bare[i]-bare[j]
    return dict(range=[i,j],combined=combined,skin=skin,hair=combined-skin)


def island(d,contrast):
    tip=(d>-9.)&(d<1.)
    base=(d>-26.)&(d<-14.)
    if not tip.any() or not base.any():
        raise ValueError('Missing hairline shoulders')
    return float(np.mean(contrast[tip])/max(.0005,np.mean(contrast[base])))


def check_trials(trials,rows):
    for t,row in zip(trials,rows,strict=True):
        if (row['hidden']!=t['hide'] or row['pose']['index']!=t['mode']
              or row['channels']!=t.get('channels',{})):
            raise ValueError('Incorrect scalp or hair material')


def reference(src,lab,opt=OPT):
    from .temple_light import registry
    area,p,r,n=registry(src,opt)
    path=lab/'motion.npz'
    record=lab/'motion.json'
    lab.mkdir(exist_ok=True,parents=True)
    if not record.exists():
        np.savez_compressed(path,points=p[None],radii=r[None],ids=area['ids'])
        write(record,dict(file=path.relative_to(CP).as_posix(),digest=digest(path),initial=n,
              sign=opt['sign'],options=dict(options=[[0]]),source=src.name,scene=digest(src/'portrait.blend')))
    doc=read(record)
    if doc['digest']!=digest(path) or doc['scene']!=digest(src/'portrait.blend') or n!=doc['initial']:
        raise ValueError('Inconsistent temporal patch')
    with np.load(path) as data:
        if (not np.array_equal(p,data['points'][0]) or not np.array_equal(r,data['radii'][0])
              or not np.array_equal(data['ids'],area['ids'])):
            raise ValueError('Changed hair positions or index')
    d=area['xy'][:,0]+opt['distance_mm'][0]
    w=area['w']*np.exp(-.5*((p[:,0,1]-opt['centre_mm'])/7.6)**2)
    return doc,d,w


def expose(src,folder,motion,cam,trials,spec=OPT,cpu=False):
    from .optical_series import check
    from .runtime import blender
    from .production_batches import on
    plan=dict(camera=cam,model=digest(src/'portrait.blend'),motion=motion,size=spec['size'],
              seed=spec['seed'],samples=spec['samples'],trials=trials,
              scripts={n:digest(ROOT/'scripts'/(n+'.py')) for n in
                      ['probe_scalp_partition','shaft_flow','publish','render','labial_light','studio']})
    if 'rect' in spec:
        plan.update(rect=[int(t) for t in spec['rect']])
    config=folder/'plan.json'
    if not config.exists():
        write(config,plan)
    if read(config)!=plan:
        raise ValueError('Different radiometric measurement requested')
    report=folder/'series.json'
    if not report.is_file():
        blender('Temporal layers '+cam,'probe_scalp_partition',folder,file=src/'portrait.blend',
                  log=folder/'cycles.log')
    rows=read(report)
    check_trials(trials,rows)
    if not check(folder,rows):
        if cpu:
            raise ValueError('Mixed devices in scalp study')
        with on('CPU'):
            return expose(src,folder/'cpu',motion,cam,trials,spec,True)
    reg=read(folder/'projection.json')
    if reg['source']!=digest(config) or reg['sha']!=digest(folder/'positions.npz'):
        raise ValueError('Unverified scalp coordinate frame')
    return folder


def profiles(path,d,w):
    from .hair_profile import trace
    from .feedback import load_rgb
    from .transport import LUMA
    from .regions import blur
    from .generate_textures import png
    l,t,r,b=read(path/'projection.json')['rect']
    images=[]
    with np.load(path/'positions.npz') as z:
        xy=z['xy']
    table=[]
    for j in range(len(read(path/'series.json'))):
        rgb=load_rgb(path/f'{j:03d}.png')
        images.append(rgb[t:b,l:r])
        gray=rgb@LUMA
        row=trace(gray,xy,d,w)
        fine=trace(np.abs(gray-blur(gray,1.75)),xy,d,w)['light']
        table.append(dict(row,contrast=fine,island=island(row['mid_mm'],fine)))
    png(path/'comparison.png',np.hstack(images))
    write(path/'readings.json',table)
    return table


def separate(src,lab,view=None,opt=OPT):
    motion,d,w=reference(src,lab,opt)
    trials=[dict(mode=0,hide=False),dict(mode=0,hide=True)]
    table={}
    for name in ('right45','right90'):
        path=expose(src,lab/name,motion,name,trials,opt)
        full,bare=profiles(path,d,w)
        gain=split(bare['light'],full['light'])
        print(name,'full / bare',gain,full['island'],bare['island'],flush=True)
        table[name]=dict(dressed=full,bare=bare,partition=gain,folder=path.relative_to(CP))
    write(lab/'separation.json',table)
    return table


def pick(photo,optical,opt=OPT):
    if len(photo)!=len(optical):
        raise ValueError('Unequal 3D and head-on sample counts')
    base=photo[0]
    skin=optical[0]
    good={}
    for i,(r,s) in enumerate(zip(photo,optical)):
        if (i and r['fit']<=base['fit']*opt['guard']['fit'] and
            s['shadow']<skin['shadow']*(1.-opt['min_shadow_gain']) and
            s['island']<=opt['max_island']*skin['island']):
            good[i]=(s['shadow']+opt['photo_weight']*(r['fit']-base['fit'])+
                    .008*max(0.,s['island']-skin['island']))
    return min(good,key=good.get) if good else None


def qualified(photo,side,opt=OPT):
    from .temporal_transport import angular_pass
    return bool(angular_pass(side,opt) and f.preserved(*photo,opt) and
               all(t['island']<=b['island']*opt['max_island'] for b,t in side))


def swatches(src,path,opt=OPT):
    from .common import TEX
    from .sideburn import hair_edge
    from .coverage import read_hair
    from .palpebral import map_data
    from .build_data import maps_for_surface
    from .pigment_delta import export
    from .regions import smooth
    import cv2 as cv
    cv.setNumThreads(4)
    base=src/'albedo.png'
    cfg=dict(config=opt,albedo=digest(base),geometry=digest(src/'delta.npy'),scene=digest(src/'portrait.blend'),
             confidence=digest(TEX/'observation.png'))
    out=path/'swatches.json'
    if out.is_file():
        info=read(out)
        if info['input']!=cfg or any(digest(CP/t['folder']/'albedo.png')!=t['channels']['albedo']['sha']
                         for t in info['trials'][1:]):
            raise ValueError('Different scalp or colour')
        return info
    hair,_=read_hair(src,'scalp')
    edge=hair_edge(hair[:,0],opt['sign'])
    pos,valid,outer,_,_=maps_for_surface(src)
    x,y,z=pos[valid].T
    select=(x*opt['sign']>=37.)&(y>opt['height_mm'][0])&(y<opt['height_mm'][1])&outer
    dist=z[select]-edge(y[select])
    pts=np.unravel_index(np.flatnonzero(valid)[select],valid.shape)
    support=cv.imread(str(TEX/'observation.png'),cv.IMREAD_GRAYSCALE)[pts].astype('f')/255.
    margin=cv.distanceTransform(valid.astype('u1'),cv.DIST_L2,5)[pts]
    weights=blend(dist,y[select],support,opt)
    weights*=smooth((margin[:,None]-3.5)/12.)*smooth((x[select,None]*opt['sign']-37.)/12.)
    active=np.any(weights!=0.,1)
    if np.any(active&(support>=opt['hidden'][1])) or not np.isfinite(weights).all():
        raise ValueError('Unprotected visible follicles')
    if active.sum()<1000:
        raise f.Weak('Insufficient support at the rear of the temple')
    pts=tuple(v[active] for v in pts)
    weights=weights[active]
    del x,y,z,pos,outer
    rgb=map_data(base)
    starting=rgb[pts]
    trials=[dict(mode=0,hide=False,index=0)]
    for k,curve in enumerate(opt['options'][1:],1):
        folder=path/f'choice_{k}'
        rgb[pts]=pigment(weights,curve,starting)
        proof=export(src,folder,'albedo',rgb)
        trials.append(dict(index=k,mode=0,hide=False,channels=dict(albedo=proof),
                       folder=folder.relative_to(CP).as_posix()))
    write(out,dict(input=cfg,trials=trials,count=active.sum(),max_support=np.max(support[active]),
              min_margin_px=np.min(margin[active]),rms=np.std(weights,axis=0)))
    print('Temporally masked scalp samples',active.sum(),np.round(np.std(weights,axis=0),4),flush=True)
    return read(out)


def portrait(path,part):
    from .feedback import load_rgb
    from .transport import LUMA
    from .shaft_flow import score
    out=[]
    for j in range(len(read(path/'series.json'))):
        image=load_rgb(path/f'{j:03d}.png')[part['area']]@LUMA
        out.append(score(part['photo'],image,part['w'],part['test'],part['px']))
    write(path/'photometry.json',out)
    return out


def angles(src,folder,view,motion,d,w,trials,opt=OPT,holdout=False):
    part=next(t for t in f.tc.targets(view) if t['sign']==opt['sign'])
    cfg=opt['holdout' if holdout else 'study']
    spec=dict(cfg,size=view['rgb'].shape[0],rect=part['box'])
    path=expose(src,folder/'reference',motion,'reference',trials,spec)
    photo=portrait(path,part)
    print('Face',np.round([r['fit'] for r in photo],6),flush=True)
    table=[]
    for name in (['right45','right90'] if holdout else ['right45']):
        prof=expose(src,folder/name,motion,name,trials,opt['angular'] if holdout else cfg)
        rows=profiles(prof,d,w)
        print(name,np.round([[r['shadow'],r['island']] for r in rows],6),flush=True)
        table.append(rows)
    return photo,table


def study(src,lab,view,opt=OPT):
    motion,d,w=reference(src,lab,opt)
    parts=separate(src,lab,view,opt)
    response=parts['right45']['partition']
    if response['combined']<.004 or response['skin']<.32*response['combined']:
        raise f.Weak('Dimming is not coming from the exposed scalp')
    report=swatches(src,lab,opt)
    trials=report['trials']
    photo,side=angles(src,lab/'fit',view,motion,d,w,trials,opt)
    chosen=pick(photo,side[0],opt)
    status=dict(selected=chosen,passed=False,fit=photo,optical=side,partition=digest(lab/'separation.json'),
             proposals=digest(lab/'swatches.json'))
    if chosen is not None:
        print('Checking pigment candidate',chosen,flush=True)
        pair=[trials[0],trials[chosen]]
        refs,views=angles(src,lab/'verify',view,motion,d,w,pair,opt,True)
        status.update(passed=qualified(refs,views,opt),photo=refs,side=views)
    write(lab/'decision.json',status)
    return status


def proposal(parent,folder,cfg,view):
    """Separate head reflectance and hair occlusion at the temporal ridge. Smooth unsupported scalp transitions while holding the observed hairline fixed. Validate two novel-view lighting profiles and a second frontal photograph-matched render."""
    from .pigment_delta import adopt
    lab=folder/'separation'/parent.name
    data=study(parent,lab,view)
    if not data['passed']:
        raise f.Weak('Temporal pigment did not preserve the frontal view and reduce the angular dip')
    item=read(lab/'swatches.json')['trials'][data['selected']]
    proof=adopt(folder,parent,'albedo',item)
    cfg['native']=dict(surface_response=dict(channels=dict(albedo=proof),choice=item['index']))
    cfg['quality']=read(parent/'params.json')['quality']
    return dict(source=parent.name,selected=item['index'],albedo=proof,decision=digest(lab/'decision.json'),
            observed=False,limitation='The side lighting constraint is an inferred scalp prior. Only the front image is observed.')


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .complexion import consistency
    from .feedback import load_rgb
    from .shaft_flow import score
    from .transport import LUMA
    record=read(folder/'changes.json')['updates']
    lab=folder/'separation'/parent.name
    report=read(lab/'decision.json')
    if (record['decision']!=digest(lab/'decision.json') or not report['passed']
         or record['selected']!=report['selected'] or record['albedo']['sha']!=digest(folder/'albedo.png')
         or report['proposals']!=digest(lab/'swatches.json') or report['partition']!=digest(lab/'separation.json')
         or not qualified(report['photo'],report['side'])):
        raise ValueError('Unverified scalp separation or pigment')
    view=selected()[0]
    item=next(p for p in f.tc.targets(view) if p['sign']==OPT['sign'])
    def frontal(src):
        gray=load_rgb(src/'matched.png',view['rgb'].shape[1::-1])[item['area']]@LUMA
        return score(item['photo'],gray,item['w'],item['test'],item['px'])
    a,b=frontal(parent),frontal(folder)
    checks=consistency(parent,folder,before,after,['hair','forehead','head'])
    g=OPT['guard']
    ok=bool(f.preserved(a,b,OPT) and after['loss']<=before['loss']*g['max_loss'] and
         checks['regional'][1,0]<=checks['regional'][0,0]*g['hair'] and
         checks['dino'][1]<=checks['dino'][0]*g['dino'] and
         checks['aligned'][1]>=checks['aligned'][0]-g['face'] and
         checks['delta_e'][1,0]<=checks['delta_e'][0,0]+g['delta'])
    return ok,dict(temple=[a,b],angles=report['side'],**checks)


def main():
    from .revision import search
    return search('skin_gradient','scalp_partition','p208_partition',proposal,criterion,
                 'front face right45 left45 right90 left90 back bare_face',errors=(f.Weak,f.tc.Weak))


if __name__=='__main__':
    main()
