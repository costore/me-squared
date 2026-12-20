"""Local diameter and growth-angle response at the transition of a clipped hairline."""
import numpy as np
from .common import ROOT,CP,read,write,digest
from .regions import smooth
from . import scalp_partition as layer,falloff as f
OPT={**layer.OPT,**read(ROOT/'configs/temporal-spacing.json')}
WORK=CP/'feedback'


def coefficients(p,r,d,response,w,opt=OPT):
    height=np.exp(-.5*((p[:,0,1]-opt['centre_mm'])/opt['height_sigma'])**2)
    front=np.exp(-.5*((d+3.5)/5.5)**2)
    gap=np.exp(-.5*((d+19.)/6.2)**2)
    forward=smooth((d+4.)/6.)
    large=smooth((r[:,0]-.025)/.027)
    return dict(height=w*height,tip=front*large,gap=gap*(1.-.53*large),edge=forward,
        sensor=w*np.clip(response,-.36,.32)*(.51+.49*height))


def variant(p,r,channels,mode,opt=OPT):
    """Modify reach along the side projection without moving any existing root."""
    if not np.any(mode):
        return p.copy(),r.copy()
    front,body,tip,turn,edge=mode
    h=channels['height']
    g=h*channels['gap']
    t=h*channels['tip']
    reach=h*channels['edge']
    # Tangential spread from the existing strand direction, including its natural scatter.
    vec=p-p[:,:1]
    q=p.copy()
    q[:,:,2]+=vec[:,:,2]*(g*turn-t*turn*.42)[:,None]
    q[:,:,1]+=vec[:,:,1]*(g*turn*.48-t*turn*.27)[:,None]
    q+=vec*(reach*edge)[:,None,None]
    delta=q-p
    length=np.max(np.linalg.norm(delta,axis=2),axis=1)
    q=p+delta*np.minimum(1.,opt['max_shift_mm']/np.maximum(length,.0001))[:,None,None]
    growth=body*g-tip*t+front*channels['sensor']+.72*edge*reach
    new=np.clip(r[:,0]*np.exp(np.clip(growth,-.4,.49)),*opt['width_mm'])
    root=np.where(abs(growth)>1.e-6,new,r[:,0])
    scale=root/np.maximum(r[:,0],1.e-7)
    thickness=r*scale[:,None]
    return q.astype('f'),thickness.astype('f')


def optical(old,new,opt=OPT):
    return bool(new['shadow']<=old['shadow']+opt['shade']
               and new['island']<=old['island']*opt['reduction']
               and old['shoulder']*.985<=new['shoulder']<=old['shoulder']*(1.+opt['max_change'])
               and old['tip']*opt['tip']<=new['tip']<=old['tip']*1.025)


def choose(photo,side,opt=OPT):
    if len(photo)!=len(side):
        raise ValueError('Unequal number of trials')
    ok=[i for i,v in enumerate(photo) if i and optical(side[0],side[i],opt)
           and v['fit']<=photo[0]['fit']*opt['guard']['fit']]
    return min(ok,key=lambda i:photo[i]['fit']/photo[0]['fit']+
              .25*side[i]['island']/side[0]['island']+.31*side[i]['shadow'],default=None)


def passed(photo,side,opt=OPT):
    if len(photo)!=2 or len(side)!=2 or any(len(a)!=2 for a in side):
        raise ValueError('Two genuine, paired views required')
    return f.preserved(*photo,opt) and all(optical(*pair,opt) for pair in side)


def package(src,lab,view,opt=OPT):
    from .anchor import Contact,stats
    from .strand_bundle import package as serialize
    from .temple_light import registry
    area,p,r,n=registry(src,opt)
    d=area['xy'][:,0]+opt['distance_mm'][0]
    w=area['w']*np.exp(-.5*((p[:,0,1]-opt['centre_mm'])/7.6)**2)
    asset=lab/'motion.npz'
    receipt=lab/'motion.json'
    cfg=dict(camera=digest(CP/'03_relief/fit.json'),src=digest(src/'matched.png'),
              version=digest(src/'portrait.blend'),settings=opt)
    if not receipt.exists():
        scalp=Contact.surface(CP/read(src/'params.json')['material']['bake_dir'])
        section=next(item for item in f.tc.targets(view) if item['sign']==opt['sign'])
        response=f.image_prior(src,view,section,p,opt)
        fields=coefficients(p,r,d,response,area['w'],opt)
        positions=[]
        radii=[]
        records=[]
        for mode in opt['modes']:
            q,t=variant(p,r,fields,mode,opt)
            ends=scalp.distance(q[:,-1])[0]
            safe=ends>opt['tip_floor']
            q[~safe]=p[~safe]
            t[~safe]=r[~safe]
            check=stats(scalp.distance(q[:,[0,-1]])[0])
            shift=np.linalg.norm(q-p,axis=2)
            if (check['unattached'] or check['submerged_tips'] or not np.array_equal(q[:,0],p[:,0])
                 or shift.max()>opt['max_shift_mm']+1.e-5 or np.min(t)<=0.):
                raise f.Weak('Warped scalp attachment')
            positions.append(q)
            radii.append(t)
            records.append(dict(contacts=check,shift_mm=shift.max(),
                     width_ratio=np.percentile(t[:,0]/r[:,0],[1,10,90,99]),
                     affected=int(np.count_nonzero(abs(t[:,0]-r[:,0])>1.e-5))))
        if not np.array_equal(p,positions[0]) or not np.array_equal(r,radii[0]):
            raise ValueError('Changed control')
        motion=serialize(asset,n,area['ids'],np.stack(positions),np.stack(radii),opt['modes'])
        write(receipt,dict(motion,records=records,input=cfg,sign=area['sign']))
    info=read(receipt)
    if info['digest']!=digest(asset) or info['input']!=cfg:
        raise ValueError('Hairline observations changed')
    return info,d,w


def contrast(row):
    x,c=[np.asarray(row[k]) for k in ('mid_mm','contrast')]
    return dict(row,shoulder=c[(x>-26)&(x<-14)].mean(),tip=c[(x>-9)&(x<1)].mean())


def study(src,lab,view,opt=OPT):
    motion,d,w=package(src,lab,view,opt)
    trials=[dict(mode=i,hide=False) for i in range(len(opt['modes']))]
    photo,side=layer.angles(src,lab/'fit',view,motion,d,w,trials,opt)
    opticals=[contrast(r) for r in side[0]]
    selection=choose(photo,opticals,opt)
    report=dict(fit=photo,side=opticals,selected=selection,verified=False,source=digest(lab/'motion.json'))
    print('Cut',selection,flush=True)
    if selection is not None:
        controls,profiles=layer.angles(src,lab/'verify',view,motion,d,w,[trials[0],trials[selection]],opt,True)
        pairs=[[contrast(row) for row in item] for item in profiles]
        report.update(photo=controls,angles=pairs,verified=passed(controls,pairs,opt))
    write(lab/'decision.json',report)
    return report


def proposal(parent,folder,cfg,view):
    """Control the sparse anterior strip by varying existing diameters and longitudinal reach, holding roots fixed. Require softer side contrast without added shadows, thinning or frontal identity loss."""
    from .coverage import read_hair
    from .lash_fit import revise
    from .shaft_flow import variant as apply
    base=WORK/read(WORK/'fold_balance.json')['best']
    if any(digest(base/k)!=digest(parent/k) for k in ('albedo.png','delta.npy','bindings.npz')):
        base=parent
    lab=folder/'spacing'/base.name
    result=study(base,lab,view)
    if not result['verified']:
        raise f.Weak('Reducing a side patch would change the frontal or illuminated profile')
    info=read(lab/'motion.json')
    p0,r0=read_hair(base,'scalp')
    mode=result['selected']
    def transform(key,p,r):
        if key!='scalp':
            return p,r,None
        if not np.array_equal(p,p0) or not np.array_equal(r,r0):
            raise f.Weak('Unregistered haircut')
        with np.load(CP/info['file']) as data:
            q,t=apply(p,r,data,mode)
        if not np.array_equal(q[:,0],p[:,0]):
            raise ValueError('Temporal roots shifted')
        return q,t,info['records'][mode]
    proof=revise(parent,folder,cfg,transform)
    cfg['native']=dict(shaft_flow=dict(source=info,mode=mode,expected=cfg['hair_variant']))
    return dict(source=base.name,selected=mode,settings=OPT['modes'][mode],diagnostics=proof['diagnostics'],
           evidence=digest(lab/'decision.json'),limits='Only the frontal crop has direct photographic evidence.')


def criterion(parent,folder,before,after):
    from .complexion import consistency
    from .analyze_photos import selected
    from .feedback import load_rgb
    from .transport import LUMA
    from .shaft_flow import score
    log=read(folder/'changes.json')['updates']
    lab=folder/'spacing'/log['source']
    data=read(lab/'decision.json')
    if (digest(lab/'decision.json')!=log['evidence'] or data['source']!=digest(lab/'motion.json')
        or not data['verified'] or data['selected']!=log['selected'] or
            not passed(data['photo'],data['angles'])):
        raise ValueError('Unverified temple trial')
    view=selected()[0]
    part=next(t for t in f.tc.targets(view) if t['sign']==OPT['sign'])
    def metric(src):
        image=load_rgb(src/'matched.png',view['rgb'].shape[1::-1])[part['area']]@LUMA
        return score(part['photo'],image,part['w'],part['test'],part['px'])
    checks=[metric(parent),metric(folder)]
    diff=consistency(parent,folder,before,after,['hair','forehead','head'])
    g=OPT['guard']
    ok=(f.preserved(*checks,OPT) and after['loss']<=before['loss']*g['max_loss']
        and diff['regional'][1,0]<=diff['regional'][0,0]*g['hair'] and
        diff['dino'][1]<=diff['dino'][0]*g['dino'] and diff['aligned'][1]>=diff['aligned'][0]-g['face']
        and diff['delta_e'][1,0]<=diff['delta_e'][0,0]+g['delta'])
    return bool(ok),dict(controls=checks,applied=read(folder/'hairstyle.json'),**diff)


def main():
    from .revision import search
    return search('cheek_relief','temporal_spacing','p211_spacing',proposal,criterion,
             'front face right45 left45 right90 left90 back',errors=(f.Weak,f.tc.Weak))


if __name__=='__main__':
    main()
