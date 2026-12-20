"""Limit recovered upper-lid pigment to supported frequencies in the observation grid."""
import numpy as np
from .common import CP,ROOT,digest,read,write
from .regions import blur
from . import fold_balance as balance,lid_coherence as prior,lid_film as film
from . import response_field as rf,pigment_delta as pigments
from .feedback import load_rgb
from .palpebral import map_data
WORK=CP/'feedback'
OPT={**balance.OPT,**read(ROOT/'configs/fold-band.json')}


def filter_field(field,weight,radius,amplitude,px):
    if (not .45<=radius<=.87 or not .9<=amplitude<=1.52 or field.shape!=weight.shape
           or np.min(weight)<0 or not np.isfinite(field).all() or not np.isfinite(weight).all()):
        raise ValueError('Invalid photometric scale')
    w=blur(weight,px*radius)
    result=blur(field*weight,px*radius)/np.maximum(.046,w)
    return np.where(weight>0.,result*amplitude,0.)


def choose(data,opt=OPT):
    selected=[]
    for j,base in enumerate(data[0]):
        a=base['search']
        def objective(i):
            b=data[i][j]['search']
            first=b['bands'][0]
            fine=first['rendered']/max(.0001,first['goal'])
            return (b['residual']/a['residual']+b['prior_error']/a['prior_error']+
                    .55*b['spectral']+.57*abs(fine-opt['target_first'])+
                    1.7*abs(b['contrast']-opt['target_contrast']))
        eligible=[i for i,row in enumerate(data) if i and row[j]['search']['contrast']>=opt['contrast_reserve']
                     and rf.improvement(a,row[j]['search'],opt)]
        k=min(eligible,key=objective,default=0)
        selected.append(k if k and rf.improvement(base['second'],data[k][j]['second'],opt) else 0)
    return selected


def instructions(src,lab,ctx,opt=OPT):
    plan=dict(base=digest(src/'portrait.blend'),support=digest(lab/'support.json'),settings=opt)
    record=lab/'swatches.json'
    if record.exists():
        made=read(record)
        if made['request']!=plan:
            raise ValueError('Different photographic support')
        for item in made['trials']:
            film.validate(src,item)
        return made
    waves=prior.directions(ctx,opt)
    trials=[dict(folder=src.relative_to(CP).as_posix(),channels={})]
    base=map_data(src/'albedo.png')
    for k,step in enumerate(opt['steps'][1:],1):
        _,cap,level,radius,amplitude=step
        first=prior.tone(ctx,waves[level],step[:3],opt)
        smoothed=filter_field(first,ctx['area'],radius,amplitude,ctx['px'])
        field=balance.conserve(smoothed,ctx['zone'],cap)
        tex=rf.project(base,ctx['weight'],ctx,field,1.,cap)
        dest=lab/'swatches'/str(k)
        proof=pigments.export(src,dest,'albedo',tex)
        trials.append(dict(folder=dest.relative_to(CP).as_posix(),channels=dict(albedo=proof)))
    write(record,dict(request=plan,trials=trials))
    return read(record)


def pilot(src,lab,view,opt=OPT):
    from .generate_textures import png
    ctx=balance.context(src,lab,view)
    recipes=instructions(src,lab,ctx,opt)
    path=pigments.capture(src,lab/'search',view,recipes['trials'],ctx['box'].tolist(),
                         opt['trial_seed'],opt['samples'],conditions=((False,False),))
    x,y,r,t=ctx['box']
    frames=[load_rgb(path/f'{i:03d}.png')[y:t,x:r] for i in range(len(recipes['trials']))]
    rows=[rf.evaluate(ctx,frame,opt) for frame in frames]
    indices=choose(rows,opt)
    for i,row in enumerate(rows):
        print('Lid band',i,np.round([[p[key]['residual'],p[key]['contrast'],p[key]['bands'][0]['rendered']]
                     for p in row for key in ['search','second']],5).tolist(),flush=True)
    png(lab/'study.png',np.vstack([view['rgb'][y:t,x:r].astype('f')/255.,*frames]))
    write(lab/'study.json',dict(rows=rows,initial=indices,series=digest(path/'series.json'),
               trials=digest(lab/'swatches.json')))
    print('Selection',indices,flush=True)
    return indices


def study(parent,lab,view,opt=OPT):
    base=WORK/read(WORK/'fold_balance.json')['best']
    folder=lab.parent.parent
    search=folder/'sensor'/base.name
    if any(digest(parent/f)!=digest(base/f) for f in ['albedo.png','optics.npz','delta.npy']):
        raise rf.Unavailable('The earlier optical controls and current pose differ')
    indices=pilot(base,search,view,opt)
    for item in read(search/'swatches.json')['trials']:
        film.validate(parent,item)
    # Proposals are selected in the earlier scene. The independent large and bare
    # images must be rendered in the actual parent, even after a distant edit.
    ctx=balance.context(parent,folder,view)
    data=read(search/'swatches.json')
    write(lab/'choice.json',dict(source=base.name,digest=digest(search/'study.json'),
                         parent=digest(parent/'portrait.blend'),indices=indices))
    report=dict(source=digest(lab/'choice.json'),verified=False,attempts=[],selected=[0,0])
    while any(indices):
        proof=film.confirm(parent,lab,view,ctx,indices,data,opt)
        report['attempts'].append(proof)
        if proof['accepted']==indices:
            report.update(verified=True,selected=indices,trial=proof['trial'])
            break
        if np.count_nonzero(proof['accepted'])>=np.count_nonzero(indices):
            raise ValueError('Unverified selection')
        indices=proof['accepted']
    write(lab/'solution.json',report)
    return report


def proposal(parent,folder,cfg,view):
    """Limit the upper-lid pigment transfer to frequencies resolved by the native camera. Preserve both the actual 4K contrast and detail power. Require transfer under different lighting with no glasses."""
    if read(WORK/'fold_balance.json')['best']=='p209_balance':
        raise rf.Unavailable('The measured lid already passed the scale check')
    lab=folder/'diagnostic'/parent.name
    result=study(parent,lab,view)
    if not result['verified']:
        raise rf.Unavailable('No band-limited eyelid passed the large and bare view')
    item=result['trial']
    film.validate(parent,item)
    proof=pigments.adopt(folder,parent,'albedo',item)
    cfg['native']=dict(surface_response=dict(channels=dict(albedo=proof),choice=result['selected']))
    cfg['quality']=read(parent/'params.json')['quality']
    return dict(source=parent.name,selected=result['selected'],albedo=proof,
              solution=digest(lab/'solution.json'),support=digest(folder/'support.json'),
              limits='The measured region lies above the eye. Actual wrinkle depth cannot be observed.')


def main():
    from .revision import search
    return search('temporal_spacing','fold_band','p212_band',proposal,balance.criterion,
            'front face eye skin bare_face right45 left45',errors=(rf.Unavailable,))


if __name__=='__main__':
    main()
