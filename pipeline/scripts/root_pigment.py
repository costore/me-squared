"""Check the material under independent lamps before applying it to the packed head."""
import numpy as np
from .common import CP,ROOT,read,write,digest
from . import sub_labial as s

OPT=read(ROOT/'configs/root-pigment.json')


def relight_change(a,b,w,opt=OPT):
    import cv2 as cv
    from .transport import LUMA
    if (a.shape!=b.shape or a.shape!=w.shape+(3,) or
          not all(np.isfinite(v).all() for v in (a,b,w)) or w.min()<0. or w.max()>1.
          or w.sum()<200 or (w<=.01).sum()<200):
        raise ValueError('Incomplete relit samples')
    # Ignore the frame border of a Cycles crop for the independent surrounding ring.
    ring=(w<=.01)&(cv.dilate((w>.01).astype('uint8'),np.ones((17,17),'uint8'))>0)
    if ring.sum()<120:
        raise ValueError('Incomplete surround')
    def lab(t):
        return cv.cvtColor(np.clip(t,0.,1.).astype('f'),cv.COLOR_RGB2LAB)
    distance=lab(b)-lab(a)
    delta=np.linalg.norm(distance,axis=2)
    def texture(t,m):
        y=np.ascontiguousarray(t@LUMA)
        fine=y-cv.GaussianBlur(y,(0,0),1.12)
        return np.sqrt(np.average(fine**2,weights=m)+.000003)
    def clip(t):
        return np.average(np.logical_or(t.max(-1)<.009,t.min(-1)>.993),weights=w)
    row=dict(mean_delta=float(np.average(delta,weights=w)),surround=float(delta[ring].mean()),
             chroma=float(np.average(np.linalg.norm(distance[:,:,1:],axis=2),weights=w)),
             texture_ratio=float(texture(b,w)/texture(a,w)),
             surround_texture=float(texture(b,ring)/texture(a,ring)),
             extremes=float(clip(b)-clip(a)))
    limits=opt['safety']
    lo,hi=limits['texture_ratio']
    row['passed']=lo<=row['texture_ratio']<=hi and all(
             row[k]<=v for k,v in limits.items() if k!='texture_ratio')
    return row


def check_controls(series,trials,observed):
    for info,test in zip(series,trials,strict=True):
        current=info['geometry']
        if (any(info[k]!=observed[k] for k in ['lens','position'])
                or current['groom']!=test['groom']['sha']
                or current['albedo']!=test['channels']['albedo']['sha']
                or current['lights']!=series[0]['geometry']['lights']):
            raise ValueError('Relighting changed calibration or material')


def check_repeat(decision,ver,large):
    trials=ver['trials']
    if (not decision['qualified'] or len(trials)!=2 or trials[1]!=decision['control']
          or trials!=large['trials'] or ver['seed']==large['seed']):
        raise ValueError('No confirmed two-resolution treatment')


def global_guard(a,b,opt=OPT):
    gate=opt['promotion']
    return bool(b['identity_cosine'] is not None
          and b['identity_cosine']>=a['identity_cosine']-gate['identity_drop']
          and b['render_landmarks']['mean_px']<=a['render_landmarks']['mean_px']+gate['landmarks_px']
          and all(b['regions'][k]['delta_e76']<=a['regions'][k]['delta_e76']+gate[k]
                 for k in ('skin','beard','lips')))


def relight(parent,lab,view,opt=OPT,run=True):
    from .runtime import blender
    from .optical_series import check
    from .feedback import load_rgb
    from .production_batches import on
    decision=read(lab/'decision.json')
    source=parent/'portrait.blend'
    if decision['source']!=digest(source):
        raise ValueError('Changed base scene')
    def history(stage):
        info=lab/(stage+'.json')
        data=read(info)
        folder=lab/data['folder']
        rows=read(folder/'series.json')
        if (decision[stage]!=digest(info) or data['sha']!=digest(folder/'series.json')
             or not data['retained'] or not check(folder,rows)):
            raise ValueError('Inconsistent treatment history')
        return read(folder/'plan.json'),rows[0]
    control,base=history('verification')
    large,_=history('large')
    check_repeat(decision,control,large)
    rect,_,w,_=s.footprint(view)
    a,b,c,d=rect
    if control['rect']!=rect:
        raise ValueError('Unexpected crop for relight')
    rig=opt['lighting']
    sites={tuple(v['Softbox']) for v in rig}
    if len(sites)!=len(rig) or len(sites)<3 or not min(t[0] for t in sites)<0.<max(t[0] for t in sites):
        raise ValueError('Need opposing keys and a third independent light')
    proofs=[]
    for index,lighting in enumerate(rig):
        options=opt['pair'].copy()
        options['seed']+=index
        request=dict(control,lighting=lighting,**options,
            rig=digest(ROOT/'configs/studio.json'),probe=digest(ROOT/'scripts/probe_tone_studio.py'))
        folder=lab/'relit'/str(index)
        doc=folder/'plan.json'
        if run and not doc.exists():
            write(doc,request)
        if request!=read(doc):
            raise ValueError('Different relighting request')
        if run and not (folder/'series.json').exists():
            with on('CPU'):
                blender('Relight '+str(index),'probe_tone_studio',folder,file=source,log=folder/'cycles.log')
        series=read(folder/'series.json')
        if not check(folder,series):
            raise ValueError('Unmatched relighting devices')
        check_controls(series,control['trials'],base)
        pair=[load_rgb(folder/f'{i:03d}.png')[b:d,a:c] for i in range(2)]
        stats=relight_change(*pair,w,opt)
        proofs.append(dict(stats,sha=digest(folder/'series.json'),lamps=lighting))
        print('Paired portrait rig',index,stats,flush=True)
    result=dict(exposures=proofs,settings=opt,
                source=digest(lab/'decision.json'),passed=all(p['passed'] for p in proofs))
    if run:
        write(lab/'relight.json',result)
    if read(lab/'relight.json')!=result:
        raise ValueError('Relight metrics are not repeatable')
    return result


def guide_changes(p,r,q,t):
    roots=max(2,1+int(.20*(p.shape[1]-1)))
    if (q.shape!=p.shape or t.shape!=r.shape or r.shape!=p.shape[:2] or
           any(not np.isfinite(x).all() for x in [p,q,r,t]) or
           not np.array_equal(p[:,:roots],q[:,:roots]) or not np.array_equal(r[:,:roots],t[:,:roots])
           or t.min()<=0. or (t>r).any()):
        raise ValueError('Unqualified root or calibre adjustment')
    diff=np.linalg.norm(p-q,axis=-1)
    return dict(moved=int((diff.max(1)>0.).sum()),thinned=int((r>t).any(1).sum()),
                count=len(p),peak_mm=float(diff.max()),min_radius_ratio=float((t/r).min()),
                fixed_per_shaft=roots)


def verify_study(plans,choice,winner):
    screen=plans['screen']
    ver=plans['verification']
    large=plans['large']
    if (len({q['seed'] for q in plans.values()})!=3
         or ver['resolution']!=screen['resolution']
         or max(large['resolution'])<4096
         or not 0<choice['choice']<len(screen['trials'])
         or screen['trials'][choice['choice']]!=winner
         or ver['trials'][0]!=screen['trials'][0]):
        raise ValueError('Wrong camera study or candidate')
    check_repeat(dict(choice,control=winner),ver,large)


def records(lab,view,opt,decision):
    from .feedback import load_rgb
    from .optical_series import check
    plans={}
    results={}
    (a,b,c,d),_,w,h=s.footprint(view,opt)
    px=s.origin(view)[1]
    goal=view['rgb'][b:d,a:c].astype('f')/255.
    names=['screen','verification','large']
    if 'print_screen' in opt:
        names.append('print_screen')
    for stage in names:
        doc=lab/(stage+'.json')
        outcome=read(doc)
        folder=lab/outcome['folder']
        plan=read(folder/'plan.json')
        plans[stage]=plan
        series=read(folder/'series.json')
        if (decision[stage]!=digest(doc) or not check(folder,series) or
            outcome['sha']!=digest(folder/'series.json') or plan['model']!=decision['source']
            or any(plan[k]!=opt[stage][k] for k in ('seed','samples'))):
            raise ValueError('Changed controlled render')
        for trial,item in zip(plan['trials'],series,strict=True):
            data=item['geometry']
            if (data['settings']!=trial['params'] or data['hair']['sha']!=trial['groom']['sha']
                  or data['pigment']!=trial['channels']['albedo']['sha']):
                raise ValueError('Groom or albedo not applied')
        frames=[load_rgb(folder/f'{i:03d}.png',plan['original'])[b:d,a:c] for i in range(len(series))]
        measured=[s.metrics(goal,x,w,h,px) for x in frames]
        if stage in ('screen','print_screen') and 'print_screen' in opt:
            i=decision['choice']
            confirm=dict(index=i,retained=bool(i and s.pass_pair(measured[0],measured[i],opt)))
        else:
            confirm=s.decision(measured,opt)
        results[stage]=measured
        if (not confirm['retained'] or any(confirm[k]!=outcome[k] for k in confirm)
             or any(abs(u[k][v]-t[k][v])>1.e-6 for u,t in zip(measured,outcome['measures'],strict=True)
                    for k in u for v in u[k])):
            raise ValueError('Cannot reproduce the pigment selection')
    if 'print_screen' in plans:
        from . import root_band
        secondary=plans.pop('print_screen')
        root_band.verify(plans['screen'],secondary,plans['verification'],plans['large'])
        if root_band.choose(results['screen'],results['print_screen'],opt)!=decision['choice']:
            raise ValueError('Changed two-scale winner')
    verify_study(plans,decision,decision['control'])
    return plans['verification']['trials']


class Unresolved(ValueError):
    pass


def settings():
    from .root_band import OPT as settings
    return settings


def proposal(parent,folder,cfg,view):
    """Estimate local pigmentation below the lower lip only within 4.6 mm of the reconstructed beard. Check additional lighting directions and retain the registered root positions."""
    from .pigment_delta import adopt
    from .beard_cut import persist
    from .production_batches import on
    lab=folder/'bench'
    opt=settings()
    with on('CPU'):
        from . import root_band
        data=root_band.study(parent,lab,view,opt)
    if not data['qualified']:
        raise Unresolved('No common native and 4K improvement for the patch below the lip')
    trials=records(lab,view,opt,data)
    control=trials[1]
    transfer=relight(parent,lab,view)
    if not transfer['passed']:
        raise Unresolved('The treatment was unstable under a change in studio keys')
    with (np.load(CP/trials[0]['groom']['file']) as a,np.load(CP/control['groom']['file']) as b):
        check=guide_changes(a['p'],a['r'],b['p'],b['r'])
        check.update(tones=int(np.sum(a['c']!=b['c'])))
    material=adopt(folder,parent,'albedo',control)
    if any(check[k] for k in ['tones','moved','thinned']):
        persist(folder,cfg,control['groom'])
    spec=dict(channels=control['channels'],groom=control['groom'],decision=digest(lab/'decision.json'),
              relight=digest(lab/'relight.json'))
    cfg['native']=dict(root_pigment=spec)
    return dict(edit=spec,material=material,guide=check,lights=transfer['exposures'])


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .feedback import load_rgb
    view=selected()[0]
    opt=settings()
    (a,b,c,d),_,w,h=s.footprint(view,opt)
    px=s.origin(view)[1]
    goal=view['rgb'][b:d,a:c].astype('f')/255.
    pair=[s.metrics(goal,load_rgb(p/'matched.png')[b:d,a:c],w,h,px) for p in (parent,folder)]
    passed=bool(global_guard(before,after) and s.pass_pair(*pair,opt))
    return passed,dict(camera_local=pair,promoted=passed,relit=digest(folder/'bench/relight.json'))


VIEWS='front left45 right45 left90 right90 face eye'


def run(name='p218_detail',source='p217_chin'):
    from . import native_pass,revision
    from .analyze_photos import selected
    parent=CP/'feedback'/source
    native_pass.prepare(parent,CP/'feedback'/name,'root_pigment',proposal,selected()[0])
    return revision.trial(parent,name,proposal,criterion,VIEWS.split())


def audit(parent,folder):
    from .analyze_photos import selected
    from .coverage import read_hair
    view=selected()[0]
    lab=folder/'bench'
    data=read(lab/'decision.json')
    spec=read(folder/'params.json')['native']['root_pigment']
    decision=read(folder/'changes.json')['updates']
    if (not data['qualified'] or spec['decision']!=digest(lab/'decision.json')
           or spec['relight']!=digest(lab/'relight.json') or data['fit']!=digest(lab/'fit.json')
           or spec!=decision['edit'] or spec['channels']!=data['control']['channels']
           or spec['groom']!=data['control']['groom']):
        raise ValueError('No independently confirmed albedo')
    albedo=spec['channels']['albedo']
    if (digest(parent/'albedo.png')!=albedo['source'] or digest(folder/'albedo.png')!=albedo['sha']
          or read(folder/'prepared.json')['albedo']!=albedo['sha']):
        raise ValueError('Unexpected material transfer')
    trials=records(lab,view,settings(),data)
    for trial,path in zip(trials,[parent,folder],strict=True):
        asset=trial['groom']
        styles=read(path/'params.json')['optical_scene']['filament']['beard']
        if digest(CP/asset['file'])!=asset['sha'] or digest(CP/styles['file'])!=styles['sha']:
            raise ValueError('Changed skin appendage')
        with np.load(CP/asset['file']) as z:
            if any(not np.array_equal(v,z[k]) for k,v in zip(['p','r','c'],
                        (*read_hair(path,'beard'),np.load(CP/styles['file'])),strict=True)):
                raise ValueError('Unregistered groom in released correction')
    report=relight(parent,lab,view,run=False)
    if not report['passed'] or report['exposures']!=decision['lights']:
        raise ValueError('Cannot reproduce the studio comparison')
    return dict(held=[read(lab/(part+'.json'))['measures'][1]['held']['score']
                for part in ('verification','large')],selected=data['choice'],
                lights=len(report['exposures']),guide=decision['guide'])


def stage():
    from .native_selection import build
    return build('chin_variant','root_pigment',218,'detail',
       'root_band sub_labial probe_sub_labial goatee beard_cut facial_fibres probe_facial_fibres '
       'probe_relay probe_tone_studio labial_light pigment_delta studio build_skin_material '
       'optical_series coverage mesh_audit surface_atlas raster anchor camera',
       ['sub-labial','root-pigment','root-band','studio','goatee','anchor'],
       criterion,audit)


def main():
    from .native_pass import perform
    return perform('chin_variant','root_pigment','p218_detail',proposal,criterion,VIEWS,Unresolved)


if __name__=='__main__':
    main()
