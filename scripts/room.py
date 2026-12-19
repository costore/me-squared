"""Match the angular distribution of incident specular light to the observed eye apertures."""
import os
import numpy as np
from .common import MODELS,ROOT,read


def latlong(directions,yaw=0.,pitch=0.):
    """Blender mapping X then Z. U runs clockwise, V here is measured from image top."""
    x,y,z=np.asarray(directions).T
    v=y*np.cos(pitch)-z*np.sin(pitch)
    w=y*np.sin(pitch)+z*np.cos(pitch)
    return np.stack([(.5-(np.arctan2(v,x)+yaw)/(2.*np.pi))%1.,np.arccos(np.clip(w,-1.,1.))/np.pi],1)


def sample(image,u,v):
    import cv2 as cv
    h,w=image.shape[:2]
    return cv.remap(image,(u*w-.5).astype('f'),np.clip(v*h-.5,0,h-1).astype('f'),
                    cv.INTER_LINEAR,borderMode=cv.BORDER_WRAP)


def lookup(image,dirs,yaw,pitch):
    u,v=latlong(dirs,yaw,pitch).T
    return sample(image,u[None],v[None])[0]


def align(image,dirs,signal,pitches,steps):
    """Search for a single world rotation. No per-object texture or camera projection."""
    best=dict(pitch=0.,yaw=0.,gain=0.,score=0.)
    truth=np.asarray(signal,dtype='f')
    if not len(dirs) or np.linalg.norm(truth)<1.e-8:
        return best
    weight=np.sqrt(np.maximum(0.,truth))
    length=np.linalg.norm(weight)
    angles=np.linspace(-np.pi,np.pi,steps,endpoint=False)
    for pitch in pitches:
        u,v=latlong(dirs,0.,pitch).T
        look=u[None]-angles[:,None]/(2.*np.pi)
        light=sample(image,look,np.broadcast_to(v,look.shape))
        pred=np.sqrt(np.maximum(light,0.))
        score=(pred@weight)/(np.maximum(1.e-6,np.linalg.norm(pred,axis=1))*length)
        j=int(np.argmax(score))
        if score[j]>best['score']:
            gain=(light[j]@truth)/max(.000001,float(light[j]@light[j]))
            best=dict(pitch=float(pitch),yaw=float(angles[j]),gain=gain,score=score[j])
    return best


def energy(image,kernel):
    import cv2 as cv
    # Pre-filter only for the angular search, preserving the original EXR for Cycles.
    return cv.GaussianBlur(image,(0,0),kernel)


def estimate(view,folder,opts,camera):
    os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR','1')
    import cv2 as cv
    from .bootstrap import fetch
    from .regions import linear,masks
    rays=np.load(folder/'returns.npy')
    y,x=rays[:,2].astype(int),rays[:,1].astype(int)
    keep=cv.erode((masks(view)['eyes']>.68).astype('uint8'),np.ones((4,4),np.uint8))[y,x]>0
    y,x=y[keep],x[keep]
    dirs=rays[keep,6:9].astype('d')
    raw=cv.cvtColor(view['rgb'].astype('f')/255.,cv.COLOR_RGB2GRAY)
    gray=linear(np.maximum(.002,raw)**camera.get('gamma',1.))/2.**camera.get('exposure',0.)
    # Remove pigment, then estimate incident radiance using Schlick's approximation.
    scale=view['row']['face_width_px']/710.
    low=energy(gray,2.86*scale)
    peak=energy(np.maximum(gray-low,.0),.84*scale)
    f0=((1.376-1.)/(1.376+1.))**2
    fresnel=f0+(1.-f0)*(1.-rays[keep,9])**5
    signal=np.minimum(9.,np.maximum(0.,peak[y,x]-.00093)/fresnel)
    table={}
    dest=MODELS/'lighting'
    dest.mkdir(parents=True,exist_ok=True)
    for name,sha in opts['environments'].items():
        file=dest/name
        fetch(file,sha,'https://dl.polyhaven.org/file/ph-assets/HDRIs/exr/2k/'+name)
        color=cv.imread(str(file),cv.IMREAD_ANYDEPTH|cv.IMREAD_COLOR)
        lum=np.clip(color,0.,opts['max_luminance'])@np.array([.0722,.7152,.2126],dtype='f')
        image=energy(lum,lum.shape[1]/222.)
        entry=align(image,dirs,signal,np.radians(opts['pitch_deg']),opts['yaw_steps'])
        table[name]=entry
    best=max(table,key=lambda k:table[k]['score'])
    choice=table[best]
    spec=dict(filename=best,sha=opts['environments'][best],rotation=[choice['pitch'],0.,choice['yaw']],
             strength=np.clip(choice['gain'],*opts['radiance_range']),limit=opts['max_luminance'])
    return spec,dict(rotation_trials=table,observation_count=len(dirs),
                glint_incident_quantiles=np.percentile(signal,[25,50,95,99]) if len(dirs) else [])


def proposal(parent,folder,cfg,view):
    """Replace the regular rectangular grid in specular returns with an angularly fitted CC0 studio environment."""
    from .runtime import blender
    opts=read(ROOT/'configs/room.json')
    if not (folder/'returns.npy').is_file():
        blender('reflection-rays','trace_reflection',folder,file=parent/'portrait.blend',log=folder/'rays.log')
    spec,record=estimate(view,folder,opts,cfg['camera'])
    cfg['optical_scene'].update(cards=[],hdri=spec,cornea_roughness=opts['roughness'])
    cfg['eyes']['lights']=[]
    cfg['quality']=opts['samples']
    return dict(settings=spec,fit=record,description='Inferred room for specular paths only. The photographed room is unknown.')


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .feedback import load_rgb
    from .ocular_fit import distance,reflections
    view=selected()[0]
    image=view['rgb'].astype('f')/255.
    target=reflections(image,view)
    scores=[reflections(load_rgb(place/'matched.png',image.shape[1::-1]),view) for place in (parent,folder)]
    errors=[distance(x,target) for x in scores]
    change=after['regions']['eyes']['delta_e76']-before['regions']['eyes']['delta_e76']
    # At this resolution a regular square panel can score well on the mean. Bound the
    # tradeoff of removing that artifact and report the actual per-iris comparison.
    return (errors[1]<=errors[0]+.6 and change<.49),dict(reference=target,iris=scores,errors=errors,eye_delta_e_change=change)


def install(settings):
    """Path-specific radiance. Camera sees the sweep even through an unobstructed pair of lens interfaces."""
    import bpy
    world=bpy.context.scene.world
    tree=world.node_tree
    n=tree.nodes
    wire=tree.links.new
    path=next(x for x in n if x.type=='LIGHT_PATH')
    main=next(x for x in n if x.type=='MIX_SHADER')
    path.location=(-1870,120)
    n['Ambient'].location=(-262,611)
    n['Backdrop'].location=(-230,-273)
    main.location=(446,180)
    next(x for x in n if x.type=='OUTPUT_WORLD').location=(680,180)

    def node(kind,label,loc):
        x=n.new('ShaderNode'+kind)
        x.name=x.label=label
        x.location=loc
        return x

    def gate(op,a,b,name,x,y):
        val=node('Math',name,(x,y))
        val.operation=op
        wire(a,val.inputs[0])
        if isinstance(b,float):
            val.inputs[1].default_value=b
        else:
            wire(b,val.inputs[1])
        return val.outputs[0]

    p=path.outputs
    glossy=gate('GREATER_THAN',p['Glossy Depth'],.5,'Has reflected',-1420,457)
    direct=gate('LESS_THAN',p['Diffuse Depth'],.5,'Before diffuse bounce',-1420,237)
    allow=gate('MULTIPLY',glossy,direct,'Specular paths',-1100,450)
    if settings.get('retinal'):
        # Preserve the measured studio illumination of rough skin. Glossy paths
        # through two lens interfaces receive the full, higher contrast room.
        deep=gate('GREATER_THAN',p['Ray Depth'],2.5,'Nested optics',-1470,783)
        full=gate('MAXIMUM',deep,.23,'Also include direct reflections',-1120,786)
        allow=gate('MULTIPLY',allow,full,'Through glazing',-823,598)
    trans=gate('LESS_THAN',p['Ray Depth'],2.5,'Single lens',-1420,-30)
    trans=gate('MULTIPLY',trans,p['Is Transmission Ray'],'Lens exit',-1100,36)
    trans=gate('MULTIPLY',trans,direct,'Direct view',-855,39)
    back=gate('MAXIMUM',trans,p['Is Camera Ray'],'Show sweep',-546,29)
    origin=node('TexCoord','Incident direction',(-1870,1130))
    rotate=node('Mapping','Room orientation',(-1584,1130))
    rotate.inputs['Rotation'].default_value=settings['rotation']
    env=node('TexEnvironment','Poly Haven • CC0',(-1305,1130))
    env.image=bpy.data.images.load(str(MODELS/'lighting'/settings['filename']),check_existing=True)
    env.image.colorspace_settings.name='Non-Color'
    limiter=node('VectorMath','Peak compression',(-885,1130))
    limiter.operation='MINIMUM'
    limiter.inputs[1].default_value=[settings['limit']]*3
    source=node('Background','Reflected studio',(-555,1130))
    source.inputs['Strength'].default_value=settings['strength']
    select=node('MixShader','Room in reflections',(49,732))
    for out,inp in [(origin.outputs['Generated'],rotate.inputs['Vector']),(rotate.outputs[0],env.inputs[0]),
               (env.outputs['Color'],limiter.inputs[0]),(limiter.outputs[0],source.inputs['Color']),
               (allow,select.inputs[0]),(n['Ambient'].outputs[0],select.inputs[1]),
               (source.outputs[0],select.inputs[2]),(select.outputs[0],main.inputs[1]),(back,main.inputs[0])]:
        wire(out,inp)
    if settings.get('return'):
        # Unit-radiance calibration measured by probe_glints. The constant term
        # is an additive broad studio return, restricted to the same paths.
        scale=node('VectorMath','Environment intensity',(-779,1506))
        scale.operation='SCALE'
        scale.inputs['Scale'].default_value=settings['strength']
        broad=node('VectorMath','Fill radiance',(-504,1506))
        broad.operation='ADD'
        broad.inputs[1].default_value=np.array([1.,.977,.954])*settings['return']
        source.location=(-179,1316)
        wire(limiter.outputs[0],scale.inputs[0])
        wire(scale.outputs[0],broad.inputs[0])
        wire(broad.outputs[0],source.inputs['Color'])
        source.inputs['Strength'].default_value=1.
    if settings.get('illuminant') is not None:
        tone=node('VectorMath','Estimated light colour',(-110,1580))
        tone.operation='MULTIPLY'
        tone.inputs[1].default_value=settings['illuminant']
        prev=source.inputs['Color'].links[0].from_socket
        source.location=(132,1364)
        wire(prev,tone.inputs[0])
        wire(tone.outputs[0],source.inputs['Color'])
    world['reflection_source']=settings['filename']
    s=bpy.context.scene
    s.cycles.max_bounces=max(s.cycles.max_bounces,11)
    s.cycles.transmission_bounces=max(s.cycles.transmission_bounces,10)
