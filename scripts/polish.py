"""Targeted second pass. Every proposal is rendered and re-detected before selection."""
import time,shutil
from pathlib import Path
import numpy as np
from .common import CP,CONFIG,ROOT,read,write,digest
from .feedback import WORK,verify_round
from .runtime import blender,python
from .analyze_photos import selected
from .correct_surface import correct

SETTINGS=read(ROOT/'configs/polish.json')
INHERIT=['params.json','albedo.png','delta.npy','bindings.npz','optics.npz',
         'trusted.png','pores.png','illumination_mask.png','roughness.png','specular.png','subsurface.png','gaze.json','hair_variant.json']


def candidate(parent,name):
    destination=WORK/name
    destination.mkdir(exist_ok=True)
    for filename in INHERIT:
        if (parent/filename).is_file():
            shutil.copyfile(parent/filename,destination/filename)
    return destination,read(parent/'params.json')


def accept(previous,current,local_improved):
    """Protect the global portrait while addressing profile and relighting defects."""
    limits=SETTINGS['limits']
    if current['identity_cosine'] is None:
        return False
    ok=(current['identity_cosine']>previous['identity_cosine']-limits['identity_drop']
        and current['loss']<previous['loss']+limits['max_loss_growth']
        and current['render_landmarks']['mean_px']<previous['render_landmarks']['mean_px']+limits['max_landmark_change_px']
        and current['regions']['skin']['delta_e76']<previous['regions']['skin']['delta_e76']+limits['max_color_change'])
    return bool(ok and (local_improved or current['loss']<previous['loss']))


def trial(parent,name,proposal,criterion,views=None):
    start=time.monotonic()
    folder=WORK/name
    before=read(parent/'metrics.json')
    if (folder/'changes.json').is_file() and read(folder/'changes.json')['parent']!=parent.name:
        raise RuntimeError('Previous version chain changed: archive '+name)
    if not (folder/'changes.json').exists():
        folder,cfg=candidate(parent,name)
        change=proposal(parent,folder,cfg,selected()[0])
        write(folder/'params.json',cfg)
        write(folder/'changes.json',dict(parent=parent.name,previous_loss=before['loss'],
              rationale=proposal.__doc__,updates=change))
    if not all((folder/file).is_file() for file in ('matched.png','scene.json','portrait.blend')):
        blender(name,'build_blender_scene',folder,log=folder/'cycles.log')
    if not all((folder/file).is_file() for file in ('comparison.png','metrics.json')):
        python(name+'-compare','evaluate',folder,log=folder/'compare.log')
    stats=verify_round(folder)
    if views:
        required=[k for k in views if not (folder/'studies'/(k+'.png')).is_file()]
        if required:
            blender(name+'-inspect','studio',*required,file=folder/'portrait.blend',log=folder/'studio.log')
    changes=read(folder/'changes.json')
    if 'result' not in changes:
        local,diagnostics=criterion(parent,folder,before,stats)
        accepted=accept(before,stats,local)
        result=dict(loss=stats['loss'],delta_loss=before['loss']-stats['loss'],
                    identity_cosine=stats['identity_cosine'],landmark_px=(stats['render_landmarks'] or {}).get('mean_px'),
                    skin_deltaE=stats['regions']['skin']['delta_e76'],elapsed_s=round(time.monotonic()-start,3))
        changes.update(local_improved=bool(local),diagnostic=diagnostics,accepted=accepted,result=result)
        write(folder/'changes.json',changes)
    print(name,changes['result'],'accepted',changes['accepted'],flush=True)
    return folder if changes['accepted'] else parent


def geometry(parent,folder,cfg,view):
    """Fix central lip gap, lateral lip intersection, ear silhouette, depth and detached strand roots."""
    return correct(parent,folder,view,SETTINGS['geometry'])


def geometry_check(parent,folder,before,stats):
    data=read(folder/'geometry.json')
    if 'contact' in data:
        ab=data['contact']
        return (ab['after']['minimum']>=0 and ab['after']['maximum']<ab['before']['maximum']),ab
    return False,data



def bake_after_fit(parent):
    high=CP/'09_sculpt'
    stage=high/'inspection.json'
    shape=digest(parent/'delta.npy')
    if (not stage.is_file() or not (high/'registered.npz').is_file() or
            read(stage)['delta_sha']!=shape):
        blender('sculpt-surface','sculpt_surface',file=parent/'portrait.blend')
    score=high/'topology.json'
    if not score.is_file() or not (high/'portrait_sculpt.npy').is_file() or read(score)['delta_sha']!=shape:
        python('rebake','final_bake')
    audit=read(score)
    if audit['triangle_reversals'] or audit['non_neighbor_intersections'] or audit['bake_coverage']<.997:
        raise ValueError('Invalid displacement surface')
    return audit


def optics(parent,folder,cfg,view):
    """Install the revised high-surface bake and add wet medial canthi, iris pigment and rectangular eyelights."""
    audit=bake_after_fit(parent)
    cfg['eyes'].update(SETTINGS['ocular'])
    cfg['material']['rebaked']=True
    return dict(tissue=cfg['eyes'],surface=audit)


def optics_check(parent,folder,before,after):
    a,b=before['regions']['eyes'],after['regions']['eyes']
    # Focused comparison of physical structure and detail, with a floor on
    # the amount of measurable contrast required at the actual eye aperture.
    return b['contrast_render']>=.64*a['contrast_photo'],dict(old=a,new=b)


def main():
    parent=WORK/read(WORK/'search.json')['best']
    parent=trial(parent,'p01_contact',geometry,geometry_check)
    from . import optical_fit
    if read(CP/'06_features/fit.json')['glasses']:
        parent=trial(parent,'p02_optics',optical_fit.proposal,optical_fit.criterion,
                     views=['front','left45','left90','right90','eye'])
    from . import intrinsic
    parent=trial(parent,'p03_intrinsic',intrinsic.proposal,intrinsic.criterion,
                 views=['front','left45','right90','eye','skin','back'])
    anchor=parent
    parent=trial(parent,'p04_occlusion',intrinsic.cleaned,intrinsic.criterion,
             views=['front','left45','right90','eye','skin'])
    from . import radiance
    # A rejected candidate may be studied in a separate branch because
    # removing illumination temporarily invalidates the previous lamp fit.
    parent=trial(WORK/'p04_occlusion','p05_dome',radiance.proposal,radiance.criterion)
    from . import strand_fit
    parent=trial(parent,'p06_strands',strand_fit.proposal,strand_fit.criterion,views=['front','right90','back','eye'])
    from .local_fit import refine_local
    parent=refine_local(parent,trial)
    from . import anatomy
    parent=trial(parent,'p07_anatomy',anatomy.proposal,anatomy.criterion)
    parent=trial(parent,'p08_ocular',optics,optics_check,views=['eye','bare_eye','bare_face','left45'])
    from . import finish_skin
    parent=trial(parent,'p09_dermis',finish_skin.proposal,finish_skin.criterion,
                 views=['bare_face','bare_eye','left45','front','skin'])
    from . import appearance
    parent=trial(parent,'p10_pigment',appearance.fix_pigment,appearance.criterion,
                 views=['bare_face','bare_eye','left45','front'])
    # Refit the camera response and UVs separately after removing trapped light.
    # The intermediate varnish-free appearance can score worse until exposure is fitted.
    clean=refine_local(WORK/'p10_pigment',trial,'clear',SETTINGS['appearance'])
    older=read(parent/'metrics.json')
    if accept(older,read(clean/'metrics.json'),True):
        parent=clean
    from . import skin_correction
    parent=trial(parent,'p11_lateral',skin_correction.proposal,skin_correction.criterion,
                 views=['left90','right90','bare_face','bare_eye','front'])
    side=trial(WORK/'p11_lateral','p12_lamps',radiance.shadow_fit,radiance.criterion,
                views=['right90','front','left45'])
    if accept(read(parent/'metrics.json'),read(side/'metrics.json'),True):
        parent=side
    parent=trial(parent,'p13_balance',skin_correction.balanced,skin_correction.compare_transition,
                 views=['left90','bare_face','front','bare_eye'])
    write(WORK/'polished.json',dict(best=parent.name))


if __name__=='__main__':
    main()
