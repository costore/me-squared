"""Fit incident light using visible geometry and keep the reference wall separate from the studio."""
from .common import read,write
from .feedback import WORK
from .polish import trial


def main():
    from . import irradiance,backdrop
    from .analyze_photos import selected
    source=WORK/read(WORK/'windows.json')['best']
    view=selected()[0]
    parent=source
    skip=[]
    if 'cast_shadow_bands' in view['ann'] and (source/'optics.npz').exists():
        parent=trial(parent,'p72_illumination',irradiance.proposal,irradiance.criterion,
                     views='bare_face eye front left45'.split())
    else:
        skip.append('No localized shadows or registered eyewear')
    if (view['seg']==0).sum()>2048:
        options=read(backdrop.ROOT/'configs/backdrop.json')
        *_,hold=backdrop.samples(view,options)
        if hold.sum()>=96 and len(hold)>=896:
            parent=trial(parent,'p73_wall',backdrop.proposal,backdrop.criterion,views=['front'])
        else:
            skip.append('Not enough unoccluded wall to recover a gradient')
    write(WORK/'recovered_room.json',dict(initial=source.name,best=parent.name,skipped=skip))


if __name__=='__main__':
    main()
