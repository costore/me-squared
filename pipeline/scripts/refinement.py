"""Remove fitting boundaries in occluded areas, then compare regional appearance histories."""
from .common import read,write
from .feedback import WORK
from .polish import trial


def main():
    from . import orbital,complexion
    source=WORK/read(WORK/'capture.json')['best']
    parent=trial(source,'p65_orbital',orbital.proposal,orbital.criterion,
                 views='bare_face eye front right45'.split())
    parent=trial(parent,'p66_complexion',complexion.proposal,complexion.criterion,
                 views='front bare_face skin left45'.split())
    write(WORK/'refinement.json',dict(initial=source.name,best=parent.name))


if __name__=='__main__':
    main()
