"""Blender / Cycles skin and the two registered resolutions."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
import numpy as np
from scripts import scene
from scripts.common import TEX,CP,CONFIG,read,REPORT

SURF=CP/'04_surface'
MAIN='Head • portrait'


def skin(options=None,base=None,sculpt=False):
    cfg=dict(roughness=1.,specular=1.,subsurface=1.,normal=.65,micro=.60,relief=.83)
    cfg.update(options or {})
    m=bpy.data.materials.new('Dermis • physical skin' if not sculpt else 'Dermis • sculpt')
    m.use_nodes=True
    m.diffuse_color=(*read(REPORT/'skin.json')['median_linear_rgb'],1.)
    nodes=m.node_tree.nodes
    nodes.clear()
    def new(t,label,x,y):
        node=nodes.new('ShaderNode'+t)
        node.location=(x,y)
        node.name=node.label=label
        return node
    link=m.node_tree.links.new
    texcoord=new('UVMap','Portrait UV',-1350,30)
    texcoord.uv_map='Portrait'
    def tex(key,y):
        node=new('TexImage',key,-1090,y)
        path=(base if (key=='base_color' and base is not None) else TEX/(key+'.png'))
        if cfg.get('rebaked') and key in ('normal','displacement'):
            path=CP/cfg.get('bake_dir','09_sculpt')/'baked'/(key+'.png')
        if base is not None and key in ('roughness','specular','subsurface'):
            candidate=Path(base).parent/(key+'.png')
            if candidate.exists():
                path=candidate
        node.image=bpy.data.images.load(str(path),check_existing=True)
        node.image.colorspace_settings.name='sRGB' if key=='base_color' else 'Non-Color'
        node.interpolation='Linear'
        node.extension='EXTEND'
        node.width=240
        link(texcoord.outputs['UV'],node.inputs['Vector'])
        return node.outputs['Color']
    output=new('OutputMaterial','Output',640,460)
    b=new('BsdfPrincipled','Skin',265,460)
    b.inputs['IOR'].default_value=1.435
    b.inputs['Subsurface Radius'].default_value=(1.,.45,.25)
    b.inputs['Subsurface Scale'].default_value=.00138
    b.subsurface_method='RANDOM_WALK_SKIN'
    b.inputs['Subsurface IOR'].default_value=1.4
    b.inputs['Subsurface Anisotropy'].default_value=.15
    link(tex('base_color',915),b.inputs['Base Color'])
    for k,s,y in [('roughness','Roughness',610),('specular','Specular IOR Level',305),
                  ('subsurface','Subsurface Weight',0)]:
        f=new('Math',k+' gain',-575,y)
        f.operation='MULTIPLY'
        f.use_clamp=True
        f.inputs[1].default_value=cfg[k]
        link(tex(k,y),f.inputs[0])
        link(f.outputs[0],b.inputs[s])
    nm=new('NormalMap','Tangent relief',-20,-340)
    nm.uv_map='Portrait'
    nm.inputs['Strength'].default_value=cfg['normal'] if not sculpt else cfg['micro']
    micro=tex('micro_normal',-620)
    if not sculpt:
        mix=new('MixRGB','Detail + pores',-300,-405)
        mix.blend_type='OVERLAY'
        mix.inputs[0].default_value=cfg['micro']
        link(tex('normal',-310),mix.inputs[1])
        link(micro,mix.inputs[2])
        link(mix.outputs[0],nm.inputs['Color'])
        dis=new('Displacement','Signed surface height',15,-800)
        dis.inputs['Scale'].default_value=read(REPORT/'skin.json')['full_range_m']*cfg['relief']
        dis.inputs['Midlevel'].default_value=.5
        link(tex('displacement',-944),dis.inputs['Height'])
        link(dis.outputs['Displacement'],output.inputs['Displacement'])
        m.displacement_method='DISPLACEMENT'
    else:
        # The sculpt already contains the measured geometry. Only add micro-normals.
        link(micro,nm.inputs['Color'])
    normal=nm.outputs['Normal']
    if cfg.get('pores'):
        normal=microstructure(new,link,normal,cfg['pores'],base,texcoord)
    link(normal,b.inputs['Normal'])
    link(b.outputs[0],output.inputs['Surface'])
    return m


def microstructure(new,link,normal,config,base,uv):
    # A separate, optional render-time band for detail finer than a texel.
    # Object coordinates are in metres, so changing camera focal length does
    # not change the physical pore scale or make the pattern slide.
    coord=new('TexCoord','Tissue coordinates',-2510,-1425)
    warp=new('TexNoise','Direction noise',-2250,-1090)
    warp.inputs['Scale'].default_value=836.
    warp.inputs['Detail'].default_value=2.
    warp.inputs['Roughness'].default_value=.58
    link(coord.outputs['Object'],warp.inputs['Vector'])
    amp=new('VectorMath','Irregular spacing',-2030,-1230)
    amp.operation='SCALE'
    amp.inputs['Scale'].default_value=.000274
    link(warp.outputs['Color'],amp.inputs[0])
    add=new('VectorMath','Distorted coordinates',-1810,-1210)
    add.operation='ADD'
    link(amp.outputs[0],add.inputs[1])
    link(coord.outputs['Object'],add.inputs[0])
    pits=new('TexVoronoi','Pore pits',-1570,-1170)
    pits.voronoi_dimensions='3D'
    pits.feature='F1'
    pits.distance='EUCLIDEAN'
    pits.inputs['Scale'].default_value=1000./config['spacing_mm']
    pits.inputs['Randomness'].default_value=1.
    link(add.outputs[0],pits.inputs['Vector'])
    lip=new('ValToRGB','Depression and rim',-1310,-1170)
    ramp=lip.color_ramp
    ramp.interpolation='EASE'
    ramp.elements[0].color=(.01,.01,.01,1.)
    ramp.elements[1].position=.38
    ramp.elements[1].color=(.72,.72,.72,1.)
    for p,a in [(.098,.17),(.204,.81)]:
        ramp.elements.new(p).color=(a,a,a,1.)
    link(pits.outputs['Distance'],lip.inputs[0])
    grain=new('TexNoise','Epidermal grain',-1530,-1600)
    grain.inputs['Scale'].default_value=8060.
    grain.inputs['Detail'].default_value=1.85
    grain.inputs['Distortion'].default_value=.17
    link(coord.outputs['Object'],grain.inputs['Vector'])
    blend=new('MixRGB','Irregular base',-975,-1280)
    blend.inputs[0].default_value=config['fine_noise']
    link(lip.outputs['Color'],blend.inputs[1])
    link(grain.outputs['Fac'],blend.inputs[2])
    bump=new('Bump','Pore relief',-200,-1210)
    bump.inputs['Distance'].default_value=config['distance_um']*1.e-6
    bump.inputs['Strength'].default_value=config['strength']
    if base and (Path(base).parent/'pores.png').exists():
        mask=new('TexImage','Regional pore weight',-963,-1660)
        mask.image=bpy.data.images.load(str(Path(base).parent/'pores.png'),check_existing=True)
        mask.image.colorspace_settings.name='Non-Color'
        link(uv.outputs['UV'],mask.inputs['Vector'])
        weight=new('Math','Pore strength',-581,-1600)
        weight.operation='MULTIPLY'
        weight.inputs[1].default_value=config['strength']
        link(mask.outputs['Color'],weight.inputs[0])
        link(weight.outputs[0],bump.inputs['Strength'])
    link(blend.outputs['Color'],bump.inputs['Height'])
    link(normal,bump.inputs['Normal'])
    return bump.outputs['Normal']


def quads_mesh(name,v,q,uv,mat):
    m=bpy.data.meshes.new(name)
    obj=scene.link(name,m)
    m.vertices.add(len(v))
    m.vertices.foreach_set('co',np.ascontiguousarray(scene.world(v),dtype='f').ravel())
    m.loops.add(q.size)
    m.loops.foreach_set('vertex_index',np.ascontiguousarray(q,np.int32).ravel())
    m.polygons.add(len(q))
    m.polygons.foreach_set('loop_start',np.arange(0,q.size,4,dtype=np.int32))
    m.polygons.foreach_set('use_smooth',np.ones(len(q),bool))
    m.update(calc_edges=True)
    layer=m.uv_layers.new(name='Portrait',do_init=False)
    layer.data.foreach_set('uv',np.ascontiguousarray(uv,dtype='f').ravel())
    m.materials.append(mat)
    m.update()
    return obj


def make_head(material,sculpt=False):
    level=CONFIG['sculpt']['levels' if sculpt else 'animation_levels']
    with np.load(SURF/f'view0_level{level}.npz') as src:
        q,uv=src['q'],src['uv']
        if sculpt:
            v=np.load(SURF/'sculpt_mm.npy')
            return quads_mesh('Head • sculpt',v,q,uv,material)
        v=src['v']
    neutral=np.load(SURF/'neutral_level1.npy')
    obj=quads_mesh(MAIN,neutral,q,uv,material)
    obj.shape_key_add(name='Neutral • estimated',from_mix=False)
    pose=obj.shape_key_add(name='Photo expression',from_mix=False)
    pose.data.foreach_set('co',np.ascontiguousarray(scene.world(v),dtype='f').ravel())
    pose.value=CONFIG['fit']['photo_expression']
    obj['source']='USC ICT FaceKit • individual perspective fit'
    obj['reference_pose']='Value 1 matches the reference. Value 0 is an estimated neutral expression.'
    obj['unknown_regions']='Depth, posterior skull and mouth interiors use statistical priors.'
    obj['units']='metres'
    scene.subd(obj,1,2)
    return obj


def proof():
    folder=CP/'05_skin'
    sc=scene.reset()
    scene.device()
    scene.quality(18,.025)
    make_head(skin())
    scene.ref_light()
    scene.camera_from_fit(read(CP/'03_relief/fit.json')['cameras'][0])
    scene.save(folder/'skin.blend')
    scene.render(folder/'skin.png')


if __name__=='__main__':
    proof()
