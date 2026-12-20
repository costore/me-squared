"""Secondary hypotheses informed by calibrated neural normal and illumination estimates."""
from pathlib import Path
import numpy as np
from .common import CP,CONFIG,ROOT,read,write,digest
from .feedback import WORK
from .polish import trial,accept
from .runtime import python,blender


def check_basis(source,parent,adjustment):
    v=np.load(parent/'delta.npy')
    if (v.shape!=adjustment.shape or not np.isfinite(adjustment).all() or
            digest(source/'delta.npy')!=digest(parent/'delta.npy')):
        raise ValueError('Invalid differential or incompatible registration')
    return True


def register(parent,folder,cfg,candidate):
    from .generate_textures import load_level
    from .bake import check_normals
    from .anatomy import update_attachments
    v,n,q,uv=load_level(0,1)
    candidate=np.ascontiguousarray(candidate,dtype=v.dtype)
    if check_normals(v,candidate,q) or not np.isfinite(candidate).all():
        raise ValueError('Pose contains flipped or invalid faces')
    np.save(folder/'delta.npy',(candidate-v).astype('f'))
    update_attachments(folder,v,candidate)
    high=folder/'high'
    sha=digest(folder/'delta.npy')
    if not (high/'registered.npz').is_file() or read(high/'inspection.json')['delta_sha']!=sha:
        blender('fit-surface-'+folder.name,'sculpt_surface',folder,file=parent/'portrait.blend',
               log=folder/'surface.log')
    if not (high/'topology.json').is_file() or read(high/'topology.json').get('delta_sha')!=sha:
        python('bake-'+folder.name,'final_bake',high,log=folder/'bake.log')
    report=read(high/'topology.json')
    if (report['delta_sha']!=sha or report['triangle_reversals'] or report['backfacing_normals'] or
        report['non_neighbor_intersections'] or report['bake_coverage']<.997):
        raise ValueError('Invalid sculpt registration')
    cfg['material'].update(rebaked=True,bake_dir=str(high.relative_to(CP)))
    return report


def normal_fit(parent,folder,cfg,view):
    """Integrate paired normal differences along calibrated viewing rays. Refit roots and rebake the displaced surface."""
    from .normal_prior import WORK as source
    from .generate_textures import load_level
    meta=read(source/'validation.json')
    shift=np.load(source/'integrated.npz')['adjustment']
    check_basis(WORK/meta['parent'],parent,shift)
    v=load_level(0,1)[0]+np.load(parent/'delta.npy')
    report=register(parent,folder,cfg,v+shift)
    return dict(alignment=meta,sculpt=report)


def normal_check(parent,folder,before,after):
    meta=read(folder/'changes.json')['updates']['alignment']
    return (meta['compatible'] and meta['max_projection_change_px']<.001),dict(
              angle_change_degrees=meta['photo_after_deg']-meta['photo_before_deg'],
              average_reprojection_px=after['render_landmarks']['mean_px'])


def main():
    parent=WORK/read(WORK/'polished.json')['best']
    prior=read(CP/'12_normals/validation.json')
    if prior['compatible']:
        parent=trial(parent,'p14_normals',normal_fit,normal_check,
                     views=['front','left45','right90','bare_face'])
    if read(CP/'11_illumination/calibration.json')['compatible']:
        from . import reflectance,radiance
        neutral=trial(parent,'p15_intrinsics',reflectance.proposal,reflectance.criterion,
                      views=['front','bare_face','bare_eye','left45','right90'])
        # The previous calibration is allowed to fail on the recovered albedo.
        # Fit a new physical lighting basis independently of that decision.
        lights=trial(WORK/'p15_intrinsics','p16_relight',radiance.shadow_fit,radiance.criterion)
        from . import shape_light
        shape=trial(WORK/'p16_relight','p17_shading',shape_light.proposal,shape_light.criterion,
                   views=['front','bare_face','left45'])
        restored=reflectance.optimize(shape,trial)
        if accept(read(parent/'metrics.json'),read(restored/'metrics.json'),True):
            parent=restored
    write(WORK/'advanced.json',dict(best=parent.name))


if __name__=='__main__':
    main()
