"""Constrain cheek priors to frequencies that preserve observed bilateral skin features."""
import numpy as np
from .common import CP,ROOT,read,write,digest
from . import cheek_relief as cr
OPT=dict(cr.OPT,**read(ROOT/'configs/relief-guard.json'))
WORK=CP/'feedback'


def already(cfg):
    return cfg['material'].get('epidermis',{}).get('detail',{}).get('molds',False)


def select(data,field,photo):
    if not len(data)==len(field['statistics'])==len(photo) or not data:
        raise ValueError('One matched photograph, macro chart and RMS estimate required per recipe')
    eligible=[dict(test,qualified=test['qualified'] and cr.signed(photo[0],pair))
               for test,pair in zip(data,photo,strict=True)]
    return cr.choose(eligible,field)


def screen(src,folder,view,opt=OPT):
    from .pigment_delta import capture
    from .skin_phase import measure
    from .feedback import load_rgb
    from .transport import LUMA
    lab=folder.parent.parent
    data=cr.slopes_on_surface(src,lab/'field',opt)
    box,source,goal,weights,px=cr.mask(view)
    plans=data['trials']
    root=capture(src,folder/'paired',view,plans,box,opt['photo_fit_seed'],
                  opt['photo_fit_samples'],conditions=((False,False),))
    photo=[]
    for j,trial in enumerate(plans):
        rgb=load_rgb(root/f'{j:03d}.png')
        actual=np.log(np.maximum(.04,rgb@LUMA))
        row=[measure(source,goal,actual,w,px) for w in weights]
        photo.append(row)
        print('Native',j,cr.signed(photo[0],row),
            np.round([[r['residual'],r['prior_error'],r['contrast'],r['drift']] for r in row],6),flush=True)
    ids=[0]+[i for i,row in enumerate(photo[1:],1) if cr.signed(photo[0],row)]
    write(folder/'photo.json',dict(data=photo,indices=ids,sha=digest(root/'series.json')))
    return ids


def calibrate(src,lab,view,opt=OPT):
    folder=lab.parent.parent
    screen_lab=folder/'screen'/src.name
    ids=screen(src,screen_lab,view,opt)
    if len(ids)<2:
        raise cr.Weak('No treatment preserved both original cheek surfaces')
    cr.slopes_on_surface(src,folder/'physical',dict(opt,mixes=[[0,0,0],[1.,1.,1.]]))
    plans=cr.plans(folder)
    work=lab/'test'
    pairs=cr.batch(src,work,[plans[j] for j in ids+[-1]],0,opt)
    data=cr.metrics(work,pairs)
    config=read(folder/'field/trials.json')
    photo=read(screen_lab/'photo.json')['data']
    f=dict(config,statistics=[config['statistics'][i] for i in ids])
    pick=select(data,f,[photo[j] for j in ids])
    result=ids[pick] if pick is not None else None
    write(lab/'proposal.json',dict(indices=ids,choice=result,photo=digest(screen_lab/'photo.json'),
                  macro=digest(work/'macro.json'),field=digest(folder/'field/trials.json')))
    print('Registered microrelief',result,flush=True)
    return result


def study(src,folder,view,opt=OPT):
    base=WORK/read(WORK/'scalp_partition.json')['best']
    for key,path in cr.materials(base).items():
        if digest(path)!=digest(cr.materials(src)[key]) or digest(base/'delta.npy')!=digest(src/'delta.npy'):
            raise cr.Weak('The cheek prior or reference sample has changed')
    exam=folder/'panel'/base.name
    idx=calibrate(base,exam,view,opt)
    if idx is None:
        raise cr.Weak('No nearby empirical prior passed the native and macro criteria')
    decision=dict(choice=idx,source=base.name,passed=False,train=digest(exam/'test/macro.json'),
                screening=digest(exam/'proposal.json'),field=digest(folder/'field/trials.json'),
                prior=digest(folder/'physical/trials.json'))
    lab=folder/'verify'/src.name
    trials=cr.plans(folder,idx)
    new=dict(cr.MACRO,native_seed=opt['photo_test_seed'],native_samples=opt['photo_test_samples'])
    capture=cr.captured(src,lab/'photo',view,trials[:2],new)
    decision['evidence']=capture
    if capture['verified']:
        validation=[]
        for k in (1,2):
            work=lab/str(k)
            pairs=cr.batch(src,work,trials,k,opt)
            validation.append(cr.metrics(work,pairs))
        decision.update(validation=validation,passed=cr.retain(*validation))
    write(lab/'decision.json',decision)
    return decision


def proposal(parent,folder,cfg,view):
    """Limit a measured subpixel prior by real bilateral image residuals first. Keep slope and pit weights independent. Verify separate spectra in two 4K regions, a second native exposure and the full face."""
    import shutil
    from .pigment_delta import adopt
    if already(cfg):
        raise cr.Weak('The parent already has an accepted measured relief prior')
    rec=study(parent,folder,view)
    if not rec['passed']:
        raise cr.Weak('Photographic or macro confirmation failed for the revised relief')
    data=read(folder/'field/trials.json')['trials'][rec['choice']]
    checks={}
    for key,path in cr.materials(parent).items():
        target=folder/(key+'.png')
        if not target.is_file() or digest(path)!=digest(target):
            shutil.copyfile(path,target)
        checks[key]=adopt(folder,parent,key,data)
    detail=cfg['material']['epidermis']['detail']
    detail.update(map=(folder/'micro_normal.png').relative_to(CP).as_posix(),
                sha=checks['micro_normal']['sha'],molds=True)
    cfg['native']=dict(surface_response=dict(channels=checks,choice=rec['choice']))
    cfg['quality']=read(parent/'params.json')['quality']
    return dict(choice=rec['choice'],channels=checks,source=parent.name,
             evidence=digest(folder/'verify'/parent.name/'decision.json'),
             provenance='Haro, Guenter, Essa. EGWR 2001. Only short-wave relief statistics. The source photo does not resolve individual pore positions.')


def criterion(parent,folder,before,after):
    doc=read(folder/'verify'/parent.name/'decision.json')
    config=read(folder/'field/trials.json')
    source=doc['source']
    proposal=folder/'panel'/source/'proposal.json'
    plan=read(proposal)
    photo=folder/'screen'/source/'photo.json'
    keep=plan['indices']
    rows=read(photo)['data']
    mapped=dict(config,statistics=[config['statistics'][i] for i in keep])
    measured=read(proposal.parent/'test'/'macro.json')['data'][:-1]
    j=select(measured,mapped,[rows[i] for i in keep])
    if (j is None or plan['choice']!=doc['choice'] or keep[j]!=doc['choice'] or
          plan['photo']!=digest(photo) or digest(proposal)!=doc['screening'] or plan['field']!=doc['field']
          or plan['macro']!=doc['train']):
        raise ValueError('Changed priors or native screening evidence')
    return cr.criterion(parent,folder,before,after)


def main():
    from .revision import search
    return search('wire_finish','relief_guard','p214_grain',proposal,criterion,
                  'front face skin bare_face left45 right45',errors=(cr.Weak,))


if __name__=='__main__':
    main()
