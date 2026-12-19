"""Measure specular paths and preserve groom changes supported by regional feedback."""
from .common import read,write
from .feedback import WORK
from .polish import trial


def main():
    from . import room,lash_fit,corneal,temples,eyelight,arch,clear_eye,local_density,bevel,inlay
    initial=WORK/read(WORK/'character.json')['best']
    parent=initial
    optics='optical_scene' in read(parent/'params.json')
    if optics:
        # Use two independent measurements of the light field before combining
        # the interventions. The radiometric probes are not automatically promoted.
        trial(parent,'p41_room',room.proposal,room.criterion,
              views=['front','eye','bare_eye','left45','left90'])
    parent=trial(parent,'p42_lashes',lash_fit.proposal,lash_fit.criterion,
            views=['front','eye','bare_eye'])
    if optics:
        trial(parent,'p43_incident',corneal.proposal,corneal.criterion,
              views=['front','eye','bare_eye','left45','left90'])
    parent=trial(parent,'p44_temples',temples.proposal,temples.criterion,
            views=['front','left45','right90','back'])
    if optics:
        parent=trial(parent,'p45_eyelight',eyelight.proposal,eyelight.criterion,
                views=['front','left45','left90','eye','bare_eye'])
    trial(parent,'p46_arch',arch.proposal,arch.criterion,views=['front','eye','bare_eye','left45'])
    if optics:
        parent=trial(parent,'p47_eye_range',clear_eye.proposal,clear_eye.criterion,
               views=['front','eye','bare_eye','left45'])
    parent=trial(parent,'p48_balance',local_density.proposal,local_density.criterion,
               views=['front','left45','eye','bare_eye'])
    if optics and (parent/'optics.npz').is_file():
        parent=trial(parent,'p49_bevel',bevel.proposal,bevel.criterion,views=['front','left45','left90','eye'])
        parent=trial(parent,'p50_inlay',inlay.proposal,inlay.criterion,views=['front','left45','right90','eye'])
    write(WORK/'aperture.json',dict(initial=initial.name,best=parent.name))


if __name__=='__main__':
    main()
