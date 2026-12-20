"""Isolate hair and optical residuals and validate the fitted fine structures."""
from .common import read,write
from .feedback import WORK
from .polish import trial


def main():
    from . import hair_density
    anchor=WORK/read(WORK/'fidelity.json')['best']
    parent=trial(anchor,'p29_density',hair_density.proposal,hair_density.criterion,
                 views=['front','left45','right90','bare_eye','bare_face','back'])
    from . import coverage,translucency
    parent=trial(parent,'p30_coverage',coverage.balance,coverage.criterion,
             views=['front','left45','right90','back','bare_face'])
    # The fitted scalp alone may leave an unobserved strip at a grazing view.
    # Never publish that unconstrained branch as a complete asset.
    if parent.name=='p29_density':
        parent=anchor
    parent=trial(parent,'p31_pigment',translucency.proposal,translucency.criterion,
                 views=['front','left45','bare_eye','bare_face'])
    write(WORK/'style.json',dict(best=parent.name,initial=anchor.name))


if __name__=='__main__':
    main()
