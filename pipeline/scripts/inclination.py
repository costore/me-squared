"""Second optical fit, measured relative to the accepted native frame."""
import numpy as np
from .common import CP,ROOT,read,write,digest
from . import pantoscopic as base,standoff as frame

WORK=CP/'feedback'
OPT=read(ROOT/'configs/inclination.json')
LIMIT=np.array([base.OPT[k] for k in ('max_shift_mm','max_tilt','max_yaw')])


def window(first,opt=OPT):
    a=np.asarray(first,dtype='d')
    if a.shape!=(3,) or not np.all(abs(a)<=LIMIT):
        raise frame.Indeterminate('No accepted fitted inclination available')
    rows=[r for r in opt['steps'] if np.all(abs(a+r)<=LIMIT)]
    if len(rows)<2 or any(rows[0]):
        raise frame.Indeterminate('No neighbourhood within the frame budget')
    return rows


def combined(first,change):
    if change not in window(first):
        raise ValueError('Frame correction outside the tested neighbourhood')
    return (np.asarray(first)+change).tolist()


def study(src,lab,view,opt=OPT):
    first=read(src/'params.json').get('native',{}).get('standoff',{}).get('step')
    return base.study(src,lab,view,dict(opt,steps=window(first,opt)))


def proposal(parent,folder,cfg,view):
    """Refine both slopes and bridge stand-off relative to the accepted frame. Lock the aperture rays and re-estimate the cast shadow footprint on the new frame."""
    lab=folder/'fit'/parent.name
    rec=study(parent,lab,view)
    if not rec['verified']:
        raise frame.Indeterminate('No secondary inclination survived independent shadow exposures')
    previous=cfg['inherited'][-1]['standoff']['step']
    step=rec['step']
    nominal=combined(previous,step)
    geo=frame.plan(parent,view)['geometry']
    with np.load(parent/'optics.npz') as raw:
        moved=base.geometry(dict(raw),np.array(geo['eye']),step,geo['depth'])
    part=folder/'change.partial.npz'
    np.savez(part,**moved)
    part.replace(folder/'optics.npz')
    cfg['native']=dict(standoff=dict(step=step,geometry=geo,guides=digest(folder/'optics.npz')))
    return dict(previous=previous,increment=step,nominal_total=nominal,
                confirmation=digest(lab/'pitch.json'),source=digest(parent/'portrait.blend'),
                note='Nominal sum of the two local edits. Actual frame clearances come from the evaluated Blender surfaces.')


def main():
    from .revision import search
    from .analyze_photos import selected
    src=WORK/read(WORK/'standoff.json')['best']
    dst=WORK/'p183_pitch'
    selector=WORK/'inclination.json'
    if selector.exists() and read(selector)['initial']==src.name:
        return
    reason=''
    try:
        window(read(src/'params.json').get('native',{}).get('standoff',{}).get('step'))
        base.prepare(src,dst,selected()[0],create=proposal)
    except frame.Indeterminate as exc:
        reason=str(exc)
        if dst.exists():
            dest=WORK/'rejected'/dst.name
            dest.mkdir(exist_ok=True,parents=True)
            i=0
            while (dest/str(i)).exists():
                i+=1
            dst.rename(dest/str(i))
    return search('standoff','inclination',dst.name,proposal,base.criterion,
           'front face eye bare_face left45 right45 left90 right90',reason=reason)


if __name__=='__main__':
    main()
