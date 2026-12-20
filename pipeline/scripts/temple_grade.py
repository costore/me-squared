"""Test projected coverage alongside the detached side-hair appearance."""
from . import temple_taper as t


def proposal(parent,folder,cfg,view):
    """Balance widths at a graded side transition using original-camera coverage residuals from the fit columns. Test the same strands again from the front and both oblique and side cameras."""
    return t.create(parent,folder,cfg,view,'temple_grade',t.GRADE)


def criterion(parent,folder,before,after):
    return t.metric(parent,folder,before,after,t.GRADE)


def stage():
    return t.build('temple_taper','temple_grade',223,'grade',criterion,t.GRADE)


def main():
    from .native_pass import perform
    return perform('temple_taper','temple_grade','p223_grade',proposal,criterion,
                   'front face left45 right45 left90 right90 eye',t.f.Weak)


if __name__=='__main__':
    main()
