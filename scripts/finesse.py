"""Recover the spatial arrangement, curvature and gauge of individual subpixel guides."""
import sys
import numpy as np
import cv2 as cv
from .common import ROOT,CP,read,write,digest
from .feedback import WORK,load_rgb
from .regions import blur
from .strand_inverse import spatial_fit,support


class GuideFailure(ValueError):
    """The real isolation does not support an inverse fit in this region."""


def performance(source,img,mask,px):
    from .filament_fit import compare
    from .evaluate import ssim
    if not np.any(mask>.5):
        raise GuideFailure('No frontal hair support')
    use=mask>.5
    amount=compare(source,img,use,px)
    score=ssim(source*255.,img*255.)
    diff=1.-np.mean(score[use])
    patch=blur(img,1.15*px)-img-(blur(source,1.15*px)-source)
    mrms=np.sqrt(np.mean(patch[use]**2))
    return dict(score=.73*amount['cost']+.591*diff+2.65*mrms,ssim=1.-diff,appearance=amount,high_rms=mrms)


def optimize(key,parent,folder,cfg,view,geometry_data=None,tuning=None):
    from .anchor import Contact,seat
    from .whisker import signals
    from .hair_density import geometry
    from .lash_fit import revise
    from .generate_textures import png
    from .runtime import blender
    cv.setNumThreads(6)
    opt=read(ROOT/'configs/strand-inverse.json')
    if tuning:
        opt[key].update(tuning)
    px=view['row']['face_width_px']/710.
    mask=support(view,key)
    if (mask>.5).sum()<1024:
        raise GuideFailure('Only a few visible guides in the photo')
    path=folder/('isolated_'+key+'.png')
    if not path.exists():
        temporary=path.with_suffix('.working.png')
        blender(key+' incidence','probe_fibres',temporary,key,
                file=parent/'portrait.blend',log=folder/'isolated.log')
        temporary.replace(path)
    geom=geometry(parent) if geometry_data is None else geometry_data
    images=signals(view,parent,path)
    contact=Contact.surface(CP/cfg['material']['bake_dir'])
    def change(region,p,r):
        if key!=region:
            return p,r,None
        data=cfg['optical_scene']
        pigment=np.zeros(len(p),'f')
        if key in data.get('filament',{}):
            pigment=np.load(CP/data['filament'][key]['file'])
        elif key=='beard' and data.get('shaft'):
            pigment=np.load(CP/data['shaft']['path'])
        try:
            x,u,record,audit=spatial_fit(geom,images,p,r,pigment,key,mask,px,opt)
        except ValueError as e:
            if 'Too few measured' in str(e) or 'Insufficient illuminated' in str(e):
                raise GuideFailure(str(e)) from e
            raise
        np.savez(folder/'fit.npz',**audit)
        png(folder/'density_update.png',.5+.62*np.dstack([audit['target'],audit['predicted'],audit['target']-audit['predicted']]))
        write(folder/'optics.json',record)
        if record['response']['error_ratio']>.88:
            raise GuideFailure('Unreliable dark fibre response')
        x,attachment=seat(x,contact,*read(ROOT/'configs/anchor.json')[key],6)
        if attachment['after']['unattached'] or attachment['after']['submerged_tips']:
            raise GuideFailure('Surface contacts could not be recovered')
        record.update(attachment=attachment)
        return x,u,record
    results=revise(parent,folder,cfg,change)
    cfg['quality']=opt[key]['samples']
    return dict(groom=results,key=key,settings=opt,isolated=digest(path),
        interpretation='Each visible guide can change its physical width, surface insertion and bend within a bounded range. Non-visible and pale fibres are not optimized as dark occluders.')


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .complexion import consistency
    from .whisker import signals
    key=read(folder/'changes.json')['updates']['key']
    view=selected()[0]
    region='hair' if key=='scalp' else key
    width=view['row']['face_width_px']/710.
    current=consistency(parent,folder,before,after,[region])
    original,prior,_=signals(view,parent,folder/('isolated_'+key+'.png'))
    trial=cv.cvtColor(load_rgb(folder/'matched.png',original.shape[::-1]),cv.COLOR_RGB2GRAY)
    mask=support(view,key)
    scores=[performance(original,img,mask,width) for img in (prior,trial)]
    with np.load(folder/'fit.npz') as info:
        held=info['weight']*info['held']
        x,y=info['origin']
    box=np.s_[y:y+held.shape[0],x:x+held.shape[1]]
    mae=[np.average(abs(original[box]-image[box]),weights=held) for image in [prior,trial]]
    ok=(mae[1]<=mae[0]*1.013 and scores[1]['score']<scores[0]['score'] and
         current['delta_e'][1,0]<current['delta_e'][0,0]+.44)
    return ok,dict(surface_scores=scores,held_luma_mae=mae,**current)


def main():
    from .surface_pass import search
    from types import SimpleNamespace
    for key,prev,record,name,views in [
            ('brows','sideburn','guide_brows','p81_arch','eye bare_eye front left45'),
            ('beard','guide_brows','guide_stubble','p82_stubble','face bare_face front right45'),
            ('scalp','guide_stubble','guides','p83_crop','front right90 left45 bare_face')]:
        def step(parent,folder,cfg,view,system=key):
            """Fit the local Cycles response to projected line coverage in a separate bare exposure. Optimize visible control points and gauge by differentiating a cubic line integral, then reproject onto actual scalp and facial triangles."""
            return optimize(system,parent,folder,cfg,view)
        search(SimpleNamespace(proposal=step,criterion=criterion),prev,record,name,views,errors=(GuideFailure,))


if __name__=='__main__':
    main()
