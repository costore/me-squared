"""Calibrate the wet conjunctiva and anterior sclera together in native surface coordinates."""
import numpy as np
from . import medial_margin as m
from .canthal import fade
from .common import ROOT,CP,read,write,digest


def field(points,center,side):
    """Taper through the nasal sector of the globe. Distances in millimetres."""
    if (side not in ('L','R') or points.ndim!=2 or points.shape[1]!=3 or center.shape!=(3,)
         or not np.isfinite(points-center).all()):
        raise ValueError('Expected a local globe and nasal insertion')
    x,y,z=(points-center).T
    inward=x if side=='R' else -x
    return (fade((inward+5.4)/4.4)*fade((4.8-inward)/2.2)
         *fade((5.8-abs(y))/3.65)*fade((10.-abs(z))/5.4))


def blend(rgba,white,fold,tip):
    if (rgba.shape!=(336,4) or not np.all((rgba>=0.)&(rgba<=1.))
            or not 0.<=white<=1.25 or not 0.<=fold<=1.28 or not 0.<=tip<=.58):
        raise ValueError('Unexpected conjunctiva colour')
    u,v=np.meshgrid(np.linspace(0.,1.,24),np.linspace(-1.,1.,14),indexing='ij')
    # Keep the inserted edge close to the scleral pigmentation. Carry the lighter
    # tissue onto the proximal half of the fold with a gradual vascular gradient.
    neck=(1.-fade((u-.31-.017*v)/.34))*(1.-.11*v**2)
    crest=fade((u-.40)/.18)*(1.-fade((u-.67)/.24))
    weight=(1.-fade((u-.12)/.27))*white+fade((u-.12)/.27)*fold
    change=neck[...,None]*weight[...,None]*[.83,1.06,.94]
    change-=tip*crest[...,None]*[.68,.60,.63]
    result=rgba.copy()
    result[:,:3]*=1.+change.reshape(-1,3)
    if not np.all((result>=0.)&(result<=1.)):
        raise ValueError('Out of gamut')
    return result


def guard(a,b,opt=m.OPT):
    if (a.ndim!=3 or a.shape[-1]!=3 or not a.size or a.shape!=b.shape
            or any(not np.all((q>=0)&(q<=1)) for q in (a,b))):
        raise ValueError('Mismatched eye cameras or empty tissue')
    gate=opt['gate']
    delta=float(abs(a-b).mean())
    hot=lambda q:float((np.dot(q,[.2126,.7152,.0722])>.87).mean())
    extra=hot(b)-hot(a)
    return {'mean_delta':delta,'excess_glare':extra,'pass':bool(
         delta<gate['max_mean_delta'] and extra<gate['max_glare'])}


OPT=dict(m.OPT,**read(ROOT/'configs/fornix.json'))


def expose(src,lab,view,key,trials,run=True,opt=OPT,side=None):
    return m.expose(src,lab,view,key,trials,run,opt,side,'probe_fornix')


def screen(src,lab,view,run=True,opt=OPT):
    controls=m.physical(src,lab,run,opt)
    folder=expose(src,lab,view,'screen',controls,run,opt)
    values=m.measures(view,[folder/f'{i:03d}.png' for i in range(len(controls))])
    choice=m.choose(values,[x['ratio'] for x in controls],opt)
    return controls,values,choice


def stable(rows):
    if not rows or not all(row==rows[0] for row in rows):
        return False
    x=rows[0]
    if set(x['states'])!={'L','R'}:
        return False
    for side,gain in zip('RL',x['settings'][1:3],strict=True):
        state=x['states'][side]
        if (abs(state['gain']-gain)>1.e-6 or not 0<state['band']['modified']<state['band']['vertices']
             or not .22<state['wet']['Roughness']<.5):
            return False
    return True


def agree(measured,macros,ratio,opt=OPT):
    names={k+'/'+x for k in ('eye','detail') for x in ('R','L')}
    if set(macros)!=names or not all(v['pass'] for v in macros.values()):
        return False
    if set(measured)!={'screen','verification','large'} or any(len(pair)!=2 for pair in measured.values()):
        return False
    cost=lambda v:sum(x['cost'] for x in v)
    return bool(all(m.accept(before,after,ratio,opt) and cost(after)<cost(before)*.98
                      for before,after in measured.values()))


def macro_check(path):
    from .feedback import load_rgb
    first,second=read(path/'series.json')
    x,y,u,v=first['box']
    def crop(i):
        rgb=load_rgb(path/f'{i:03d}.png')
        if [rgb.shape[1],rgb.shape[0]]!=read(path/'plan.json')['resolution']:
            raise ValueError('Macro sampling grid differs')
        patch=rgb[y+2:v-2,x+2:u-2]
        if not patch.size or float(patch.mean())<.03:
            raise ValueError('No eye pixels')
        return patch
    return guard(crop(0),crop(1))


def study(src,lab,view,run=True,opt=OPT):
    trials,scores,k=screen(src,lab,view,run,opt)
    if opt.get('fixed'):
        from .canthal_transfer import locked
        if not locked(trials):
            raise m.Uncertain('Cannot reproduce the fixed control')
        k=1
    if not k:
        raise m.Uncertain('No profile reduced the measured medial crease safely')
    if run:
        print('Photometric preference',k,trials[k],flush=True)
    pair=[trials[0],trials[k]]
    records=[]
    proofs={}
    def record(folder,i):
        shots=read(folder/'series.json')
        records.append(shots[i]['geometry'])
        proofs[folder.relative_to(lab).as_posix()]=dict(
             series=digest(folder/'series.json'),plan=digest(folder/'plan.json'))
    record(lab/'screen',k)
    measured={'screen':[scores[0],scores[k]]}
    for key in ('verification','large'):
        path=expose(src,lab,view,key,pair,run,opt)
        values=m.measures(view,[path/'000.png',path/'001.png'])
        measured[key]=values
        record(path,1)
        if run:
            print(key,[sum(x['cost'] for x in v) for v in values],flush=True)
    macros={}
    for stage in ('eye','detail'):
        for side in 'RL':
            path=expose(src,lab,view,stage,pair,run,opt,side)
            record(path,1)
            macros[stage+'/'+side]=macro_check(path)
    if not stable(records):
        raise ValueError('Different tissue, scleral or wet layer in one view')
    passed=agree(measured,macros,trials[k]['ratio'],opt)
    info=dict(source=digest(src/'portrait.blend'),choice=k,control=trials[k],qualified=passed,
              geometry=records[0],trials=scores,proofs=proofs,macros=macros,scores=measured,
              profile=digest(lab/'shape/profile.json'))
    doc=lab/'decision.json'
    if run and not doc.exists():
        write(doc,info)
    if read(doc)!=info:
        raise ValueError('Reference, profile or macro confirmation changed')
    return info


def change(info,doc):
    return dict(edit=dict(decision=digest(doc),control=info['control']),qualified=info['qualified'],
                profile=info['profile'],macro=info['macros'])


def proposal(parent,folder,cfg,view,key='fornix',opt=OPT):
    """Lift the measured neck of the medial fold and match the scleral colour across it. Retain both lid margins, eye radii and the insertion. Check independent native and 4K samples plus bare eye macro views on both sides."""
    lab=folder/'bench'
    doc=lab/'decision.json'
    info=study(parent,lab,view,run=not doc.exists(),opt=opt)
    update=change(info,doc)
    cfg['native']={key:update['edit']}
    return update


def final_check(before,after,info,shots,opt=OPT):
    from .root_pigment import global_guard
    gate=opt['protect']
    face=bool(global_guard(before,after) and all(
        after['regions'][k]['delta_e76']<before['regions'][k]['delta_e76']+gate[k]
        for k in ('eyes','skin')) and after['identity_cosine']>=before['identity_cosine']-gate['identity']
        and after['render_landmarks']['mean_px']<=before['render_landmarks']['mean_px']+gate['landmark'])
    cost=lambda x:sum(t['cost'] for t in x)
    local=bool(m.accept(*shots,info['control']['ratio'],opt) and cost(shots[1])<cost(shots[0])*.98)
    return bool(local and face and info['qualified']),dict(frames=shots,qualified=info['qualified'],
                 local=local,face=face)


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    shots=m.measures(selected()[0],[parent/'matched.png',folder/'matched.png'])
    return final_check(before,after,read(folder/'bench/decision.json'),shots)


def audit(parent,folder,key='fornix',opt=OPT):
    from .analyze_photos import selected
    lab=folder/'bench'
    info=study(parent,lab,selected()[0],run=False,opt=opt)
    cfg=read(folder/'params.json')
    update=change(info,lab/'decision.json')
    if (read(folder/'prepared.json')['statistics']!=info['geometry']
          or read(folder/'changes.json')['updates']!=update or cfg['native'][key]!=update['edit']):
        raise ValueError('Mismatched local scleral adjustment')
    return dict(profile=info['profile'],ratio=info['control']['ratio'],
                qualified=info['qualified'],macros=info['macros'])


def stage():
    from .native_selection import build
    return build('brow_axes','fornix',233,'fornix',
           'medial_margin probe_medial_margin canthus_profile probe_canthus_profile '
           'canthal duct lacrimal optical_series root_pigment studio trace_reflection '
           'raster camera pigment_delta anchor',
           ['fornix','medial-margin','canthus-profile','canthal','duct','lacrimal',
            'root-pigment','studio','anchor'],criterion,audit)


def main():
    from .native_pass import perform
    return perform('brow_axes','fornix','p233_fornix',proposal,criterion,
                   'front face left45 right45 left90 right90 eye',m.Uncertain)


if __name__=='__main__':
    main()
