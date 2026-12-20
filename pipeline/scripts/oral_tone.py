"""Photometric adjustment of visible lip pigment along and across the measured oral aperture."""
import cv2 as cv
import numpy as np
from .regions import smooth,linear
from .common import ROOT,read,write


def changes(target,render,coverage,seam,held,px,gamma):
    # A common shift in exposure is ambiguous with normal/curvature. Limit
    # luminance most strongly, and keep the two lips separate in arc coordinates.
    h,w=coverage.shape
    y,x=np.indices((h,w),dtype='f')
    arc=np.asarray(seam,'f')[None,:]
    d=(y-arc)/px
    midpoint=.5*(h-1)
    def warp(frame,offset):
        return cv.remap(frame,x,np.ascontiguousarray(y+offset,dtype='f'),cv.INTER_LINEAR,
                        borderMode=cv.BORDER_CONSTANT)
    a,b=[linear(np.clip(image,0.,1.)**gamma) for image in (target,render)]
    residual=.625*np.tanh(np.log((a+.013)/(b+.013))/.625)
    gap=smooth((abs(d)-2.7)/5.4)
    weight=coverage*gap*(~held)
    usable=weight*smooth((np.minimum(target.mean(2),render.mean(2))-.026)/.068)
    usable*=1.-smooth((np.maximum(target.max(2),render.max(2))-.845)/.128)
    field=np.zeros_like(target)
    for polarity in (-1.,1.):
        active=usable*(polarity*d>0)
        f=warp(np.dstack([residual*active[:,:,None],active]),arc-midpoint)
        def neighbourhood(across,along):
            g=cv.GaussianBlur(f,(0,0),along*px,sigmaY=across*px)
            g=warp(g,midpoint-arc)
            return g[:,:,:3]/np.maximum(.014,g[:,:,3:4])
        low=neighbourhood(9.74,14.39)
        mid=neighbourhood(3.27,7.32)
        fine=neighbourhood(1.24,2.43)
        band=.786*low+.854*(mid-low)+.473*(fine-mid)
        value=band.mean(2,keepdims=True)
        colour=band-value
        adapted=.286*np.tanh(value/.347)+.16*np.tanh(colour/.143)
        mask=smooth(coverage)*gap*(polarity*d>0)
        field+=mask[:,:,None]*adapted
    return field


def details(ref,image,m,seam,px,held):
    y=np.arange(ref.shape[0])[:,None]
    d=(y-seam)/px
    error=np.mean(abs(ref-image),axis=2)
    fields={'top':d<-3.82,'lower_contact':(d>=4.)&(d<25.),
            'lower_roll':d>=25.,'aperture':abs(d)<2.6}
    return {key:np.average(error,weights=m*active*held)*255 for key,active in fields.items()
            if (m*active*held).sum()>8.}


def proposal(parent,folder,cfg,view):
    """Solve separate chromatic residuals along the curved boundaries of both lips. Preserve occlusion at the closed aperture and reserve blocks for a second measurement."""
    from .complexion import apply_field
    from .generate_textures import png
    from .striations import local_images
    from .measured_depth import tiles
    cv.setNumThreads(6)
    opt=read(ROOT/'configs/oral-tone.json')
    (x,y),target,(img,),m,seam,px=local_images(view,[parent])
    held=tiles(m.shape,max(4,round(px*opt['held_block'])))
    gamma=cfg['camera']['gamma']
    dose=changes(target,img,m,seam,held,px,gamma)*opt['gain']
    field=np.zeros_like(view['rgb'],dtype='f')
    field[y:y+m.shape[0],x:x+m.shape[1]]=dose
    np.savez(folder/'response.npz',gain=dose,validation=held,origin=[x,y])
    png(folder/'dose.png',.5+dose)
    report=apply_field(parent,folder,field,opt['limits'])
    cfg['quality']=opt['samples']
    return dict(opt=opt,log_irradiance=np.percentile(dose[m>.54],[1,50,99],axis=0),surface=report,
           held=int(((m>.5)&held).sum()),earlier=details(target,img,m,seam,px,held))


def criterion(parent,folder,before,after):
    from .striations import local_images
    from .analyze_photos import selected
    from .complexion import consistency
    _,target,images,m,seam,px=local_images(selected()[0],[parent,folder])
    held=np.load(folder/'response.npz')['validation']
    records=[details(target,img,m,seam,px,held) for img in images]
    costs=[np.mean([v for k,v in record.items() if k!='aperture']) for record in records]
    other=consistency(parent,folder,before,after,['lips'])
    return costs[1]<costs[0] and other['color_improved'],dict(held_means=costs,profile_errors=records,**other)


if __name__=='__main__':
    import sys
    from .surface_pass import search
    search(sys.modules[__name__],'canthus','oral','p79_rouge','front face bare_face right45')
