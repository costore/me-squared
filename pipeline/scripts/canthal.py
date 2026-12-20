"""Fit the front fold of the lacrimal lake against the actual sclera, in millimetres."""
import numpy as np
from .common import ROOT,CP,read,write


def fade(u):
    s=np.clip(u,0.,1.)
    return s*s*(3.-2.*s)


def attachment(points,center,radius):
    d=np.linalg.norm(points-center,axis=-1)-radius
    return dict(open_fraction=float((d[0]>.0).mean()),max_edge_mm=d[0].max(),
             min_edge_mm=d[0].min(),nearest_transition=int(np.argmax(d.min(1)>0)))


def overlap(boundary,center,radius,direction,reach,inset,height):
    """Extend the canthal arc onto the white of the eye, with a recessed insertion and two folds."""
    p=np.array(boundary,dtype='d')-center
    n,k=p.shape[:2]
    if direction not in (-1.,1.) or np.min(np.diff(p[:,:,0],axis=0)*direction)<.0004:
        raise ValueError('Canthal edge must run towards the nose')
    u,v=np.meshgrid(np.linspace(0.,1.,n),np.linspace(-1.,1.,k),indexing='ij')
    x,y,z=p.transpose(2,0,1)
    bulge=np.exp(-((v-.014)/.854)**2)
    along=(1.-fade(u/.56))**1.14
    x-=direction*reach*along*(1.035-.15*bulge+.036*v)
    y+=along*(.175*v+.028)
    cap=radius**2-x*x-y*y
    influence=1.-fade((u-.108)/.36)
    if np.any((cap<2.)&(influence>.012)) or np.any((cap[0]<12.)):
        raise ValueError('The fitted eye does not meet the intended medial canthus')
    # The inserted edge is under the globe, not a vertical cut through the reflected pupil.
    envelope=-inset+fade(u/.133)*(inset+.097+.081*bulge)
    fold=np.exp(-((u-.219-.062*bulge+.025*v)/.084)**2)*bulge
    second=np.exp(-((u-.121-.054*bulge+.025*v)/.052)**2)
    envelope+=height*(1.16*fold+.31*second)
    shaped=np.sqrt(np.maximum(0.,(radius+envelope)**2-x*x-y*y))
    z[:]=shaped*influence+z*(1.-influence)
    chroma=.068+.932*fade((u+.022*v+.027*bulge-.052)/.32)
    return p+center,chroma


def globe(side):
    import bpy
    from .scene import BASIS
    node=bpy.data.objects['Gaze.'+side]
    obj=bpy.data.objects['Sclera.'+side]
    center=(np.array(node.matrix_world.translation)@BASIS)*1000.
    radius=1000.*np.linalg.norm(np.asarray(obj.data.vertices[0].co))
    return center,radius


def apply(side,opt):
    import bpy
    from .scene import BASIS,world
    obj=bpy.data.objects['Medial canthus.'+side]
    center,r=globe(side)
    raw=np.array([obj.matrix_world@pt.co for pt in obj.data.vertices])
    pts=(raw@BASIS*1000.).reshape(24,14,3)
    fitted,ratio=overlap(pts,center,r,1 if side=='R' else -1,
                           opt['reach_mm'],opt['inset_mm'],opt['fold_mm'])
    report=dict(before=attachment(pts,center,r),after=attachment(fitted,center,r),globe_mm=r)
    if (report['after']['open_fraction'] or np.any(np.diff(fitted[:,:,0],axis=0)*(1 if side=='R' else -1)<=0)
         or abs(np.linalg.det(np.asarray(obj.matrix_world)[:3,:3])-1.)>1.e-5):
        raise ValueError('Lacrimal margin still disconnected from the scleral shell')
    obj.data.vertices.foreach_set('co',np.ascontiguousarray(world(fitted.reshape(-1,3)),dtype='f').ravel())
    obj.data.update()
    mat=obj.data.materials[0]
    tree=mat.node_tree
    ps=tree.nodes['Principled BSDF']
    ps.inputs['Subsurface Weight'].default_value=opt['subsurface']
    ps.inputs['Coat Roughness'].default_value=opt['roughness']
    ps.inputs['Coat Weight'].default_value=opt['coat']
    ps.inputs['Roughness'].default_value=opt['dispersion']
    ends=np.array(opt['colors'])
    color=ends[0]+(ends[1]-ends[0])*ratio.reshape(-1,1)
    shading=obj.data.color_attributes.new(name='Plica • vascular margin',type='FLOAT_COLOR',domain='POINT')
    rgba=np.c_[color,np.ones(len(color))]
    shading.data.foreach_set('color',np.ascontiguousarray(rgba,dtype='f').ravel())
    node=tree.nodes.new('ShaderNodeVertexColor')
    node.layer_name=shading.name
    node.location=(-350,244)
    tree.links.new(node.outputs['Color'],ps.inputs['Base Color'])
    obj['insertion_mm']=-report['after']['max_edge_mm']
    return report


def install(opt,folder):
    import bpy
    bpy.context.view_layer.update()
    data={side:apply(side,opt) for side in ['R','L']}
    write(folder/'canthus.json',data)


def proposal(parent,folder,cfg,view):
    """Bridge the medial conjunctival edge into the scleral shell and add a broad, wet plica. Vascular pigmentation fades on the transition."""
    opt=read(ROOT/'configs/canthal.json')
    cfg['optical_scene']['canthal']=opt
    cfg['quality']=opt['samples']
    return dict(parameters=opt,confidence='Exposed lid margin from photograph. Shape of the inserted fold and vascular colour are inferred.')


def criterion(parent,folder,before,after):
    from .analyze_photos import selected
    from .feedback import load_rgb
    v=selected()[0]
    insertions=read(folder/'canthus.json')
    px=v['row']['face_width_px']/710.
    h,w=v['rgb'].shape[:2]
    photo=v['rgb'].astype('f')/255.
    old,new=[load_rgb(place/'matched.png',(w,h)) for place in [parent,folder]]
    region=[]
    for i in [133,362]:
        x,y=v['pts'][i,:2]
        x=x+np.sign(x-w/2)*8.55*px
        sy,sx=np.ogrid[:h,:w]
        area=(((sy-y)/(10.2*px))**2+((sx-x)/(16.55*px))**2)<1.
        region.append([255.*np.mean(abs(img-photo)[area]) for img in (old,new)])
    a,b=np.mean(region,axis=0)
    accepted=all(d['after']['open_fraction']==0. and d['after']['nearest_transition']>0
              and d['after']['min_edge_mm']>-.36 for d in insertions.values())
    return accepted and b<a+2.1,dict(contact=insertions,rgb_error=region,
                                      delta_e=[d['regions']['eyes']['delta_e76'] for d in (before,after)])


if __name__=='__main__':
    import sys
    from .surface_pass import search
    from .feedback import WORK
    source=WORK/read(WORK/'lip_relief.json')['best']
    reason='' if read(source/'params.json')['eyes'].get('caruncle') else 'No registered lacrimal lake'
    search(sys.modules[__name__],'lip_relief','canthus','p78_plica','front eye bare_eye bare_face left45',reason)
