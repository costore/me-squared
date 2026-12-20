"""Fit a finite-depth rolled eyewire inside the measured silhouette."""
import numpy as np


def rolling(points,origin,front,back,power,gauge):
    """Roll a superelliptic section into a sight-line-aligned die. All dimensions in mm."""
    center=points.mean(axis=1,keepdims=True)
    depth=origin[2]-center[...,2:]
    if np.min(depth)<=front or min(front,back,gauge)<=0 or power<2.:
        raise ValueError('Invalid roll dimensions')
    axis=points[:,:1]-center
    axis=axis.copy()
    axis[...,2]=0.
    mag=np.linalg.norm(axis,axis=2,keepdims=True)
    if np.min(mag)<1.e-5:
        raise ValueError('Degenerate optical section')
    axis/=mag
    visible=origin+(points-origin)*(depth/(origin[2]-points[...,2:]))
    offsets=np.sum((visible-center)*axis,axis=-1,keepdims=True)
    lo,hi=offsets.min(1,keepdims=True),offsets.max(1,keepdims=True)
    angle=(np.arange(points.shape[1])*(2.*np.pi/points.shape[1]))[None,:,None]
    x,y=np.cos(angle),-np.sin(angle)
    radius=(abs(x)**power+abs(y)**power)**(-1./power)
    lateral=(hi+lo)*.5+(hi-lo)*.5*radius*x*gauge
    z=(front-back)*.5+(front+back)*.5*radius*y
    # The real taper is sub-degree over the entire lens. The raised inward
    # bevel remains fixed on the front lip of the die, independent of depth.
    return origin+(center+axis*lateral-origin)*(1.-z/depth)


def profile_cost(tone,highlight,center_px,width_px,shadow):
    score=tone+.42*highlight+.048*center_px+.023*width_px+.00124*shadow
    return dict(tone=tone,highlight=highlight,center_px=center_px,width_px=width_px,shadow=shadow,score=score)


def match(old,new):
    return bool(new['score']<old['score'] and new['width_px']<=old['width_px']+.147 and
                new['center_px']<=old['center_px']+.18 and new['shadow']<=old['shadow']+.85)


def install(opt):
    import bpy
    from . import scene
    origin=np.array(bpy.context.scene.camera.location)@scene.BASIS*1000.
    for side in 'RL':
        ob=bpy.data.objects['Eyewire.'+side]
        if ob.get('stock_rear_mm'):
            raise ValueError('Already rolled')
        raw=np.empty(len(ob.data.vertices)*3,'f')
        ob.data.vertices.foreach_get('co',raw)
        P=raw.reshape(-1,20,3)@scene.BASIS*1000.
        q=rolling(P,origin,opt['front_mm'],opt['back_mm'],opt['power'],opt['gauge'])
        ob.data.vertices.foreach_set('co',np.ascontiguousarray(scene.world(q),dtype='f').ravel())
        ob['stock_rear_mm']=opt['back_mm']
        ob['stock_front_mm']=opt['front_mm']
        ob['section_exponent']=opt['power']
        ob.data.update()
    bsdf=bpy.data.materials['Black plum lacquer'].node_tree.nodes['Principled BSDF']
    bsdf.inputs['Roughness'].default_value=opt['roughness']
    bsdf.inputs['Metallic'].default_value=opt['metallic']
    bsdf.inputs['Base Color'].default_value=(*opt['reflectance'],1.)
    bsdf.inputs['Coat Roughness'].default_value=opt['coat']


def proposal(parent,folder,cfg,view):
    """Test a rounded eyewire profile with an extended lens seat. Preserve the measured image bounds, then check roll highlights and shadows in the same exposure."""
    from .common import read,ROOT
    opt=read(ROOT/'configs/rim-section.json')
    cfg['optical_scene']['rolled_stock']=opt
    cfg['quality']=opt['samples']
    return dict(before_mm=1.38,section=opt,inferred='The optical frame depth is estimated from one view')


def score_shadow(view,parent,folder):
    from .practicals import sections,darkness,scan
    from .transport import LUMA
    from .regions import blur
    from .feedback import load_rgb
    coords=[sections([s],1.) for s in view['ann']['cast_shadow_bands']]
    def measure(photo):
        lum=blur(photo@LUMA,2.)
        return np.array([darkness(scan(lum,xy),u).mean()*255. for xy,_,u,_ in coords])
    values=[measure(view['rgb'].astype('f')/255.)]+[measure(load_rgb(z/'matched.png',view['rgb'].shape[1::-1])) for z in (parent,folder)]
    return values


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from . import bevel
    view=selected()[0]
    result,record=bevel.criterion(parent,folder,before,after)
    target,u,v=score_shadow(view,parent,folder)
    a=profile_cost(*record['before']['components'],np.abs(u-target).mean())
    b=profile_cost(*record['after']['components'],np.abs(v-target).mean())
    return match(a,b),dict(before=a,after=b,shadow_bands=[target,u,v],wire_only=result)


if __name__=='__main__':
    import sys
    from .surface_pass import search
    from .analyze_photos import selected
    reason='' if 'cast_shadow_bands' in selected()[0]['ann'] else 'No optical frame shadow annotations'
    search(sys.modules[__name__],'guides','wire_depth','p84_roll','front eye face left45 left90',reason)
