"""Constrain the pigment extension to surface points actually invisible through the fitted spectacles."""
from .common import ROOT,CP,TEX,read,write,digest
from . import uncovered as u
from .regions import smooth
from . import ray_map
import numpy as np
import cv2 as cv

OPT=read(ROOT/'configs/hidden-skin.json')
WORK=CP/'feedback'
PATCH=WORK/'p170_uncovered'
LENS=WORK/'p168_field/rays'


def opacity(core,visibility,detected,unit,opt=OPT):
    if core.shape!=visibility.shape or visibility.shape!=detected.shape or unit<=0:
        raise ValueError('Registration domains differ')
    hidden=(visibility<opt['visibility'])&(detected>opt['distance'])
    step=cv.distanceTransform(hidden.astype('u1'),cv.DIST_L2,5)/unit
    return core*smooth((step-opt['inset_texels'])/opt['ramp_texels'])*smooth(detected/opt['regained'])


def splice(base,retouch,current):
    if base.shape!=retouch.shape or base.dtype!=retouch.dtype or base.shape!=current.shape or base.dtype!=current.dtype:
        raise ValueError('Incompatible UV channels')
    mask=np.any(retouch!=base,axis=2) if base.ndim==3 else retouch!=base
    if np.any(current[mask]!=base[mask]):
        raise ValueError('The proposed atlas change intersects a recent material edit')
    out=current.copy()
    out[mask]=retouch[mask]
    return out


def settings(opt=OPT):
    return dict(u.OPT,shades=opt['strength'],proof_samples=opt['samples'],inspection_seed=opt['seed'])


def constrain(src,lab,view,opt=OPT):
    from .raster import sample
    from .generate_textures import png
    lab.mkdir(exist_ok=True,parents=True)
    if digest(src/'delta.npy')!=digest(LENS/'delta.npy'):
        raise ValueError('Cage changed after lens registration')
    baseline=PATCH/'bare/lensless.npz'
    domain=PATCH/'domain.npz'
    if (read(PATCH/'bare/test.json')['footprint']!=digest(baseline) or read(PATCH/'domain.json')['domain']!=digest(domain)):
        raise ValueError('Incomplete bare footprint')
    with np.load(domain) as z:
        core,donor,box,ref,screen_w=[z[k] for k in ('core','donor','bounds','reference','screen_w')]
    with np.load(baseline) as z:
        uv,w,hidden=z['uv'],z['weight'],z['hidden']
    size=np.load(CP/'05_skin/valid.npy',mmap_mode='r').shape
    exposed,trust=ray_map.recover(ray_map.exposure(LENS,'bare'),size)
    x,y,r,b=box
    local=uv-[x,y]
    def reverse(points,confidence):
        return ray_map.reverse(points,confidence,(b-y,r-x),w.shape,ray_map.OPT['uv_edge_texel_limit'])
    # Inspect the same atlas coordinates, independent of their apparent motion through glass.
    screen,known=reverse(exposed-[x,y],trust)
    bare,valid=reverse(local,w)
    recovered=sample(hidden,bare)*valid
    alpha=opacity(core,known,recovered,size[0]/u.OPT['atlas'],opt)
    support=alpha>.01
    if np.any(known[alpha>0.]>=opt['visibility']):
        raise ValueError('Spill onto an observed point')
    on_skin=sample(alpha,local)
    screen=hidden*on_skin
    if support.sum()<opt['min_texels'] or (screen>.41).sum()<opt['min_screen']:
        raise u.Weak('Insufficient interior after separating visibility')
    old=read(PATCH/'domain.json')
    out=lab/'domain.npz'
    np.savez_compressed(out,core=alpha,donor=donor,bounds=box,regained=screen,
                        reference=ref,reveal=on_skin*screen_w,screen_w=screen_w)
    info=dict(earlier=digest(domain),source=src.name,domain=digest(out),atlas_box=box,
              previous=old['support'],support=int(support.sum()),screen=int((screen>.41).sum()),
              maximum_seen=float(known[alpha>0.].max()),excluded=int(((core>.01)&~support).sum()),
              visibility=digest(LENS/'bare.exr'),config=opt)
    write(lab/'domain.json',info)
    png(lab/'visibility.png',np.dstack([core-alpha,alpha,known]))
    png(lab/'restored.png',np.dstack([hidden-screen,screen,screen_w*.17]))
    return info


def evaluate(src,lab,view,opt=OPT):
    if not (lab/'domain.json').is_file():
        constrain(src,lab,view,opt)
    info=read(lab/'domain.json')
    if (info['config']!=opt or info['visibility']!=digest(LENS/'bare.exr') or
        info['earlier']!=digest(PATCH/'domain.npz') or info['domain']!=digest(lab/'domain.npz')):
        raise ValueError('Stale lens visibility')
    return u.evaluate(src,lab,view,settings(opt))


def proposal(parent,folder,cfg,view):
    """Reproject the refracted and unobstructed camera rays to common UV coordinates. Only infer narrow fully hidden bands. Protect every observed texel and each new lid edit, then measure actual paired lensless images."""
    from .release_maps import channels
    from .generate_textures import load_level
    from .mesh_audit import seam_statistics
    from .palpebral import map_data
    source=WORK/read(WORK/'soft_skin.json')['best']
    if digest(source/'delta.npy')!=digest(parent/'delta.npy') or digest(source/'optics.npz')!=digest(parent/'optics.npz'):
        raise u.Weak('Geometry changed since deocclusion measurement')
    lab=folder/'transfer'
    evidence=evaluate(source,lab,view)
    if not evidence['pass_both']:
        raise u.Weak('No improvement in the hidden interior under both lights')
    index=evidence['selected']
    spec=read(lab/'projection.json')['maps'][index]
    if not u.supported(evidence['trials'][0],evidence['trials'][index],settings()):
        raise ValueError('Unverified interior treatment')
    initial=channels(source,read(source/'params.json')['material'])
    current=channels(parent,cfg['material'])
    _,_,q,uv=load_level(0,1)
    proof={}
    for key,item in spec['channels'].items():
        name='base_color' if key=='albedo' else key
        original,active=initial[name],current[name]
        new=lab/'tests'/str(index)/(key+'.png')
        dst=folder/(key+'.png')
        if digest(original)!=item['source'] or digest(new)!=item['sha']:
            raise ValueError('Unexpected measured optical patches')
        raw=lambda f:cv.imread(str(f),cv.IMREAD_UNCHANGED)
        try:
            updated=splice(raw(original),raw(new),raw(active))
        except ValueError as error:
            raise u.Weak(str(error)) from error
        edited=int((np.max(np.abs(updated.astype('f')-raw(active).astype('f')),axis=-1)>0.).sum())
        tmp=dst.with_suffix('.partial.png')
        if not cv.imwrite(str(tmp),updated,[cv.IMWRITE_PNG_COMPRESSION,3]):
            raise IOError('Could not store hidden skin')
        tmp.replace(dst)
        seams=[seam_statistics(q,uv,map_data(p)) for p in (active,dst)]
        if seams[1]['max_abs_rgb_255']>seams[0]['max_abs_rgb_255']+.001:
            raise u.Weak('UV seam change in deocclusion')
        proof[key]=dict(source=digest(active),sha=digest(dst),measurement=item,changed=edited,seams=seams)
    cfg['material']['epidermis'].update(map=(folder/'film.png').relative_to(CP).as_posix(),sha=proof['film']['sha'])
    cfg['native']=dict(surface_response=dict(channels=proof,choice=index))
    # Match the parent's sampling schedule to avoid conflating Monte Carlo noise with a narrow edit.
    cfg['quality']=read(parent/'params.json')['quality']
    return dict(source=source.name,control=evidence['trials'][0],applied=evidence['trials'][index],
                mask=read(lab/'domain.json'),transfer=proof,exposure=digest(lab/'study.json'),
                limits='Only adjacent skin is known. Texture under the frame remains an inferred extension.')


def criterion(parent,folder,before,after):
    from .complexion import consistency
    from .feedback import load_rgb
    data=consistency(parent,folder,before,after,['periocular','eyes','forehead','nose','skin','head'])
    col=lambda key:[m['regions'][key]['delta_e76'] for m in (before,after)]
    evidence=read(folder/'transfer/study.json')
    thermal=np.abs(load_rgb(parent/'matched.png')-load_rgb(folder/'matched.png'))
    skin,eyes=col('skin'),col('eyes')
    ok=(u.safe(skin,eyes,data) and col('forehead')[1]<col('forehead')[0]*u.OPT['guard']['forehead']
        and thermal.mean()<OPT['halo'] and u.supported(evidence['trials'][0],evidence['trials'][evidence['selected']],settings()))
    return bool(ok),dict(**data,skin=skin,eyes=eyes,change=thermal.mean(),fraction_rgb_above_005=(thermal>.05).mean())


def main():
    from .revision import search
    selector=read(WORK/'uncovered.json')
    ready=selector['best']==selector['initial'] and (PATCH/'study.json').exists()
    search('temple_density','hidden_skin','p174_inset',proposal,criterion,'front bare_front bare_face face left45 right45 skin',
           '' if ready else 'No rejected frame transfer to constrain',errors=(u.Weak,))


if __name__=='__main__':
    main()
