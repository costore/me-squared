"""Region-specific geometry from measured aperture moments and mesh contacts."""
import numpy as np
import cv2 as cv
from .bake import check_normals
from .common import CP,read,write
from .correct_surface import commissures,lip_section,section_stats,attachment_offset
from .reconstruct_face import restore
from .generate_textures import load_level
from .regions import smooth


def aperture(gray,center,scale):
    cx,cy=center
    sx,sy=round(scale*37),round(scale*17)
    a=max(0,int(cy)-sy)
    b=max(0,int(cx)-sx)
    cut=gray[a:int(cy)+sy,b:int(cx)+sx].astype(float)
    y,x=np.mgrid[:len(cut),:cut.shape[1]]
    mid=np.median(cut)
    threshold=min(40.,mid*.49)
    weight=smooth((threshold-cut)/max(7.,threshold*.48))
    weight*=np.exp(-((x+b-cx)/(34*scale))**6-((y+a-cy)/(17*scale))**6)
    if weight.sum()<2:
        return np.asarray(center),np.array([9.,3.])*scale
    weight/=weight.sum()
    pos=np.stack([x+b,y+a],2)
    mu=(pos*weight[:,:,None]).sum((0,1))
    return mu,np.sqrt((weight[:,:,None]*(pos-mu)**2).sum((0,1)))


def nasal_measure(img,view):
    scale=view['row']['face_width_px']/710
    return [aperture(img,np.mean(ctrl,axis=0),scale) for ctrl in view['ann']['nostrils']]


def shape(v,view,cam,prior):
    xy=cam.project(v)
    screen=xy.copy()
    depth=cam.depth(v)
    scale=view['row']['face_width_px']/710
    photo=cv.cvtColor(view['rgb'],cv.COLOR_RGB2GRAY)
    ref=nasal_measure(photo,view)
    measurements=nasal_measure(prior,view)
    corrections=[]
    for j,((a,ref_size),(b,obs_size)) in enumerate(zip(ref,measurements)):
        sign=2*j-1
        gap=np.clip((a-b)*.86,-5.5*scale,5.5*scale)
        factors=np.clip(1.+.82*(ref_size/np.maximum(obs_size,.6)-1.),[.64,.93],[1.09,1.22])
        corrections.append(dict(source=a,previous=b,sigma_source=ref_size,sigma_render=obs_size,
                                transform=factors,translation=gap))
        local=(xy-b)/scale
        u,w=local.T
        margin=smooth((v[:,2]-91.)/13.)*smooth((sign*v[:,0]-2.)/4.)
        support=np.exp(-(u/33.)**4-(w/23.)**2)*margin
        screen+=support[:,None]*(gap+(xy-b)*(factors-1.))
        # Broaden the curve above the nostril and round the pinched inferior
        # margin. Depth and projection are optimised separately.
        outward=u*sign
        top=np.exp(-((outward-48.)/19.)**2-((w+43.)/26.)**2)*margin
        tip=np.exp(-((outward-53.)/21.)**2-((w+1.)/13.)**2)*margin
        upper=np.exp(-((outward-37.)/21.)**2-((w+18.)/23.)**2)*margin
        screen[:,0]+=sign*(3.55*top-2.3*tip)*scale
        screen[:,1]+=tip*1.46*scale
        depth-=1.61*upper+.36*top
    return cam.unproject(screen,depth).astype('f'),corrections


def update_attachments(folder,v,new):
    # Reattach the revised groom rather than the initial estimate.
    from .face_model import load
    cfg=read(folder/'params.json')
    src=CP/cfg.get('hair_variant','07_groom')
    bindings={}
    for key in read(src/'groom.json'):
        xyz=np.load(src/(key+'.npz'))['positions'][:,0,:]
        bindings[key]=attachment_offset(xyz,v,new-v).astype('f')
    ids=np.unique(load().faces[24692:25018])
    old=np.load(CP/'03_relief/geometry.npz')['posed'][0]
    bindings.update(tear_ids=ids,tear_offsets=attachment_offset(old[ids],v,new-v).astype('f'))
    np.savez(folder/'bindings.npz',**bindings)


def proposal(parent,folder,cfg,view):
    """Correct mouth corners beyond the primary contact samples, adjust alar arc and nostril height and width."""
    v,n,q,_=load_level(0,1)
    current=v+np.load(parent/'delta.npy')
    candidate=current.copy()
    report={}
    if 'lip_seam' in view['ann']:
        candidate=commissures(current,n)
        report['contact']=section_stats(lip_section(candidate,n,q))
    if 'nostrils' in view['ann']:
        cam=restore(CP/'03_relief')[0].cameras[0]
        img=cv.resize(cv.imread(str(parent/'matched.png'),0),view['rgb'].shape[1::-1],interpolation=cv.INTER_AREA)
        trial,measurements=shape(candidate,view,cam,img)
        step=1.
        while step>.1 and check_normals(v,candidate+(trial-candidate)*step,q):
            step*=.75
        if step>.1:
            candidate+=step*(trial-candidate)
            report['nose']=measurements
        report['gain']=step
    if check_normals(v,candidate,q):
        raise ValueError('A face folded during anatomical fit')
    np.save(folder/'delta.npy',candidate-v)
    update_attachments(folder,v,candidate)
    report.update(peak_shift_mm=np.linalg.norm(candidate-current,axis=1).max(),triangle_reversals=0)
    write(folder/'structure.json',report)
    return report


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    view=selected()[0]
    info=read(folder/'structure.json')
    if 'nose' not in info:
        return False,info
    img=cv.resize(cv.imread(str(folder/'matched.png'),0),view['rgb'].shape[1::-1],interpolation=cv.INTER_AREA)
    measured=nasal_measure(img,view)
    a=b=0.
    for props,(mu,sigma) in zip(info['nose'],measured):
        target=np.array(props['source'])
        spread=np.array(props['sigma_source'])
        a+=np.linalg.norm(target-props['previous'])+np.linalg.norm(spread-props['sigma_render'])
        b+=np.linalg.norm(target-mu)+np.linalg.norm(spread-sigma)
    return b<a,dict(centroid_and_spread_before=a/2,centroid_and_spread_after=b/2,final=measured)
