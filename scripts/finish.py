"""Compare calibrated, independently editable hair, specular and tissue changes."""
from pathlib import Path
from .common import ROOT,CP,CONFIG,read,write
from .feedback import WORK
from .polish import trial,accept


def main():
    parent=WORK/read(WORK/'advanced.json')['best']
    from . import groom_evidence
    parent=trial(parent,'p18_fibres',groom_evidence.proposal,groom_evidence.criterion,
                 views=['front','bare_face','bare_eye','left45'])
    parent=trial(parent,'p19_trim',groom_evidence.trim_fit,groom_evidence.criterion,
                 views=['front','bare_eye'])
    from .analyze_photos import selected
    if selected()[0]['ann'].get('cast_shadow_bands') and (parent/'optics.npz').exists():
        from . import cast_light
        parent=trial(parent,'p20_key',cast_light.proposal,cast_light.criterion)
    # A very small local gain is insufficient if the whole-face score has regressed.
    baseline=WORK/read(WORK/'advanced.json')['best']
    if read(parent/'metrics.json')['loss']>read(baseline/'metrics.json')['loss']:
        parent=baseline
    parent=trial(parent,'p21_groom',groom_evidence.selective,groom_evidence.criterion,
                 views=['front','bare_eye'])
    from . import ocular_fit
    parent=trial(parent,'p22_window',ocular_fit.proposal,ocular_fit.criterion,
                 views=['bare_eye','eye','front','left45','left90'])
    parent=trial(parent,'p23_refraction',ocular_fit.return_path,ocular_fit.criterion,
                 views=['eye','front','left45','left90'])
    if (WORK/'p15_intrinsics'/'albedo.png').is_file():
        from . import dermal_solver
        parent=trial(parent,'p24_continuity',dermal_solver.proposal,dermal_solver.criterion,
                     views=['bare_face','front','bare_eye','left45','right90'])
    write(WORK/'finished.json',dict(best=parent.name))


if __name__=='__main__':
    main()
