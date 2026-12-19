"""Re-estimate light transport and resolve the camera-dependent response of fine hair."""
from .common import read,write
from .feedback import WORK
from .polish import trial


def main():
    from . import practicals,sensor
    from .analyze_photos import selected
    source=parent=WORK/read(WORK/'tissue.json')['best']
    cfg=read(source/'params.json')
    view=selected()[0]
    if ('cast_shadow_bands' in view['ann'] and 'calibrated' in cfg['light']
        and (parent/'optics.npz').exists()):
        parent=trial(parent,'p63_spots',practicals.proposal,practicals.criterion,
                     views='front bare_face eye right45'.split())
    parent=trial(parent,'p64_sensor',sensor.proposal,sensor.criterion,
                 views='front bare_face eye skin left45'.split())
    write(WORK/'capture.json',dict(initial=source.name,best=parent.name))


if __name__=='__main__':
    main()
