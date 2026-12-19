"""Resolve measured optical paths, individual facial hair and lip detail."""
from .common import read,write
from .feedback import WORK
from .polish import trial


def main():
    from . import vertex
    anchor=WORK/read(WORK/'detail.json')['best']
    parent=anchor
    if (parent/'optics.npz').exists():
        parent=trial(parent,'p36_vertex',vertex.proposal,vertex.criterion,
                 views=['front','left45','left90','right90','eye'])
        from . import refitter
        parent=trial(parent,'p37_window',refitter.proposal,refitter.criterion,
                 views=['front','bare_face','left45','eye'])
    from . import glints
    parent=trial(parent,'p38_glints',glints.proposal,glints.criterion,
              views=['front','eye','bare_eye','bare_face','left45'])
    from . import vermilion
    parent=trial(parent,'p39_vermilion',vermilion.proposal,vermilion.criterion,
              views=['front','bare_face','left45'])
    from . import eyelid
    if 'optical_scene' in read(parent/'params.json'):
        parent=trial(parent,'p40_meniscus',eyelid.proposal,eyelid.criterion,
              views=['front','eye','bare_eye','bare_face'])
    write(WORK/'character.json',dict(initial=anchor.name,best=parent.name))


if __name__=='__main__':
    main()
