"""Physical continuity of the final displacement, pigment and pore distribution."""
from .common import read,write
from .feedback import WORK
from .polish import trial


def main():
    from . import cast_relief
    anchor=WORK/read(WORK/'style.json')['best']
    parent=trial(anchor,'p32_relief',cast_relief.proposal,cast_relief.criterion,
                 views=['front','left45','bare_face','bare_eye'])
    from . import lateral
    parent=trial(parent,'p33_lateral',lateral.proposal,lateral.criterion,
                 views=['front','left45','right45','bare_face','skin'])
    parent=trial(parent,'p34_marks',lateral.coherent,lateral.criterion,
                 views=['front','left45','right45','bare_face'])
    from . import penumbra
    parent=trial(parent,'p35_penumbra',penumbra.proposal,penumbra.criterion,
                 views=['front','left45','bare_face','bare_eye'])
    write(WORK/'detail.json',dict(initial=anchor.name,best=parent.name))


if __name__=='__main__':
    main()
