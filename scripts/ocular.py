"""Refine apparent translucency, lash geometry and the coupled reflection of two eyes."""
from .common import read,write
from .feedback import WORK
from .polish import trial


def main():
    from . import conjunctiva,lid_fan,aperture_light
    source=WORK/read(WORK/'structure.json')['best']
    parent=source
    optics='optical_scene' in read(source/'params.json')
    if optics:
        parent=trial(parent,'p57_sclera',conjunctiva.proposal,conjunctiva.criterion,
                       views=['eye','bare_eye','front','left45'])
    parent=trial(parent,'p58_palpebral',lid_fan.proposal,lid_fan.criterion,
                    views=['eye','bare_eye','front','right45'])
    if optics and (WORK/'p43_incident/cycles_directions.npy').is_file():
        parent=trial(parent,'p59_slats',aperture_light.proposal,aperture_light.criterion,
                       views=['eye','bare_eye','front','left45'])
        parent=trial(parent,'p60_spill',aperture_light.constrained,aperture_light.criterion,
                       views=['front','eye','bare_eye','left45'])
    write(WORK/'ocular.json',dict(initial=source.name,best=parent.name))


if __name__=='__main__':
    main()
