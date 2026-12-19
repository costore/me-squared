"""Refine local anatomy and preserve guide attachment to the revised sculpt."""
from .common import read,write
from .feedback import WORK
from .polish import trial


def main():
    from . import hidden_groom,nasal,cartilage,whisker,anchor,gauge
    from .analyze_photos import selected
    source=WORK/read(WORK/'aperture.json')['best']
    parent=source
    ann=selected()[0].get('ann') or {}
    skipped=[]
    if 'brows' in ann and (parent/'optics.npz').is_file():
        parent=trial(parent,'p51_covered_brow',hidden_groom.proposal,hidden_groom.criterion,
                views=['bare_front','left45','bare_face','eye','front'])
    if 'alar' in ann and 'nostrils' in ann:
        parent=trial(parent,'p52_wing',nasal.proposal,nasal.criterion,
                views=['front','left45','bare_face','right45','skin'])
    try:
        cartilage.source(read(cartilage.ROOT/'configs/cartilage.json')['scan'])
    except (OSError,RuntimeError,ValueError) as exc:
        skipped.append(dict(stage='p53_pinna',reason=str(exc),fallback='Unmodified ICT ear geometry'))
    else:
        parent=trial(parent,'p53_pinna',cartilage.proposal,cartilage.criterion,
                views=['front','left90','right90','left45','right45'])
    if 'optical_scene' in read(parent/'params.json'):
        parent=trial(parent,'p54_beard',whisker.proposal,whisker.criterion,
                views=['front','bare_face','left45','right90'])
    parent=trial(parent,'p55_seated',anchor.proposal,anchor.criterion,
            views=['front','left45','bare_face','eye'])
    if 'shaft' in read(parent/'params.json').get('optical_scene',{}):
        parent=trial(parent,'p56_grain',gauge.proposal,gauge.criterion,
               views=['front','bare_face','right45','left45'])
    write(WORK/'structure.json',dict(best=parent.name,initial=source.name,skipped=skipped))


if __name__=='__main__':
    main()
