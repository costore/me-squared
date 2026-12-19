"""Reconcile the frontal cut with its measured line orientation and off-axis coverage."""
from .common import read,write
from .feedback import WORK
from .polish import trial


def main():
    from . import shear
    source=WORK/read(WORK/'follicles.json')['best']
    parent=trial(source,'p69_crop',shear.proposal,shear.criterion,
                 views='front bare_face left45 right45'.split())
    write(WORK/'cropped.json',dict(initial=source.name,best=parent.name))


if __name__=='__main__':
    main()
