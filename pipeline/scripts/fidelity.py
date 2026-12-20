"""Independent physical light/skin branch, evaluated against the accepted same-view state."""
from .common import ROOT,CP,read,write
from .feedback import WORK
from .polish import trial,accept


def main():
    from . import transport
    previous=WORK/read(WORK/'finished.json')['best']
    branch=WORK/'p24_continuity'
    if not (branch/'metrics.json').exists():
        branch=previous
    parent=trial(branch,'p25_transport',transport.proposal,transport.criterion)
    from . import periocular
    parent=trial(parent,'p26_aperture',periocular.proposal,periocular.criterion,
                 views=['front','bare_eye','eye','right45'])
    from . import tissue_shape,shape_light
    parent=trial(parent,'p27_fold',tissue_shape.proposal,shape_light.criterion,
                 views=['front','bare_face','right45'])
    from . import pigment
    parent=trial(parent,'p28_transition',pigment.adjust_material,pigment.material_check,
                 views=['front','bare_face','bare_eye','left45','skin'])
    # Keep the relighting branch independent until its colour response has converged.
    parent=pigment.search(WORK/'p28_transition',trial)
    before=read(previous/'metrics.json')
    after=read(parent/'metrics.json')
    promote=accept(before,after,True)
    write(WORK/'fidelity.json',dict(best=(parent if promote else previous).name,
          reference=previous.name,alternative=parent.name,accepted=promote,
          comparative_loss=[before['loss'],after['loss']]))


if __name__=='__main__':
    main()
