"""Fit smaller structures unresolved by the original density-only groom."""
from .common import read,write
from .feedback import WORK
from .polish import trial


def main():
    from . import filament_fit
    source=WORK/read(WORK/'refinement.json')['best']
    parent=trial(source,'p67_eyebrow',filament_fit.brows,filament_fit.criterion,
                 views='bare_face eye front left45'.split())
    parent=trial(parent,'p68_whiskers',filament_fit.beard,filament_fit.criterion,
                 views='face skin front right45'.split())
    write(WORK/'follicles.json',dict(initial=source.name,best=parent.name))


if __name__=='__main__':
    main()
