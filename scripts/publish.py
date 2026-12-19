"""Pack the selected Cycles portrait and actual displaced sculpt as portable Blender files."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
import numpy as np
from scripts.common import CP,OUT,ROOT,REPORT,CONFIG,read,write,digest
from scripts import scene,studio
from scripts.build_skin_material import MAIN,skin,quads_mesh

TITLES=['01 • Portrait','02 • Photo match']
HELP="""静态肖像   /   PORTRAIT

01 • Portrait     影棚布光。按 F12 渲染，切换相机可选 45°、90°、近景和背面。
02 • Photo match  同一组几何和材质，使用拟合的原照相机、灯光和曝光。
两场景共用模型，修改其一也会影响另一场景。

05 • Spectacles   镜框和镜片。可整组关闭渲染。
04 • Groom        五组原生 Curves，分别控制头发、眉毛、睫毛、胡须、汗毛。
02 • Eyes         Gaze.R 与 Gaze.L 为空物体，子物体包括角膜、瞳孔、虹膜及巩膜。
01 • Face         在可编辑版本选择 Head • portrait，进入材质节点 Dermis。
                 使用区域遮罩控制程序化毛孔，Pore strength 节点可调至 0。
                 照片姿态为 Photo expression = 1。基础形状是估计的中性头部。
                 眼球、眼镜及毛发按照片姿态拟合，暂未绑定中性形变。
                 雕刻版已包含几何起伏，无需重复连接位移。

数据范围    拍摄焦距和尺寸为估计。遮挡区、耳后、口腔、头部深度、细微毛孔、
           个体毛发走向及皮肤散射均含推断。外观评分不等同于身份概率。
           静态资产。几何、曲线和灯光均可独立编辑。无后台脚本。
保存文件采用米制。镜片和透明角膜在实体视口设为线框，Cycles 中保留真实折射。
"""


def performance():
    cfg=CONFIG['render']
    gpu=scene.device()=='GPU'
    env=read(REPORT/'environment.json')
    available=env.get('available_bytes',0)
    constrained=available<12*1024**3
    factor=.60 if not gpu or constrained else 1.
    samples=max(12,round(cfg['samples']*factor))
    previous=bpy.context.scene.cycles
    old_bounces=(previous.max_bounces,previous.transmission_bounces)
    scene.quality(samples,cfg['adaptive']*(1.22 if constrained else 1.))
    s=bpy.context.scene
    if bpy.data.collections.get('09 • Reflection cards') or s.world.get('reflection_source'):
        s.cycles.max_bounces=max(9,old_bounces[0])
        s.cycles.transmission_bounces=max(8,old_bounces[1])
    s.cycles.adaptive_min_samples=min(samples,12 if gpu and not constrained else 6)
    s.cycles.use_auto_tile=constrained
    if constrained:
        s.cycles.tile_size=512
    s.render.use_persistent_data=False
    s.render.image_settings.color_depth='16'
    s.render.image_settings.compression=35
    s.render.use_file_extension=True
    if not gpu or constrained:
        for m in bpy.data.objects[MAIN].modifiers:
            if m.type=='SUBSURF':
                m.render_levels=min(1,m.render_levels)
    return dict(samples=samples,backend='GPU' if gpu else 'CPU',adaptive=s.cycles.adaptive_threshold,
                constrained=constrained)


def groups(head):
    # Independent selections on a continuous surface retain the concentric
    # upper/lower lip loops and the skin transition around the vermilion.
    pts=head.data.shape_keys.key_blocks['Photo expression'].data
    xyz=np.empty(len(pts)*3,'f')
    pts.foreach_get('co',xyz)
    x,y,z=(xyz.reshape(-1,3)@scene.BASIS*1000).T
    ax=abs(x)
    lip=(ax<25.)&(z>93.)&(y>-39.)&(y<-15.)
    seam=-26.95-.0055*x*x
    brow=(ax<55.)&(ax>10.)&(y>44.)&(y<62.)&(z>57.)
    masks={'Upper lip':lip&(y>=seam),'Lower lip':lip&(y<seam),
           'Lids':(ax<49.)&(ax>13.)&(y>25.)&(y<44.)&(z>69.),
           'Nose':(ax<20.)&(y>-11.)&(y<35.)&(z>99.),
           'Right brow':brow&(x<0.),'Left brow':brow&(x>=0.),
           'Ears':(ax>66.)&(y>-18.)&(y<54.)&(z<31.)&(z>-32.),
           'Jaw':(y<-35.)&(y>-82.)&(z>58.)}
    for title,mask in masks.items():
        indices=np.flatnonzero(mask).tolist()
        if not indices:
            raise ValueError('Empty region selection '+title)
        head.vertex_groups.new(name=title).add(indices,1.,'REPLACE')


def configure_screen(head):
    s=bpy.context.scene
    for obj in s.objects:
        obj.select_set(False)
        if obj.name.startswith(('Lens.','Lens ','Cornea.','Tear line.')):
            obj.display_type='WIRE'
        if obj.type=='LIGHT':
            obj.hide_select=True
    bpy.context.view_layer.objects.active=head
    head.select_set(True)
    n=head.data.materials[0].node_tree.nodes
    n.active=n['base_color']
    # Keep the scene immediately navigable on devices without a realtime path tracer.
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type!='VIEW_3D':
                continue
            view=area.spaces.active
            view.clip_start=.001
            view.clip_end=30
            view.region_3d.view_location=(0.,-.053,.018)
            view.region_3d.view_distance=.54
            view.shading.type='SOLID'
            view.shading.color_type='TEXTURE'
            view.shading.light='STUDIO'
            view.shading.show_specular_highlight=False
            if screen.name.startswith('Layout'):
                view.overlay.show_overlays=False
                view.region_3d.view_perspective='CAMERA'
                view.region_3d.view_camera_zoom=14.
                view.camera=s.camera
    s.camera.data.passepartout_alpha=1.


def texts(folder):
    from scripts.credits import notice
    cfg=read(folder/'params.json')
    bpy.data.texts.new('Credits.txt').write(notice(cfg))
    if cfg.get('auricle_prior'):
        bpy.data.texts.new('Ear attribution.txt').write(
             (ROOT/'licenses/Artec-Ear-CC-BY-3.0.txt').read_text())
    bpy.data.texts.new('Read me.txt').write(HELP+'\nFit version  '+folder.name+'\n')
    bpy.data.texts.new('Fit.json').write((folder/'metrics.json').read_text())


def layout():
    s=bpy.context.scene
    s.name=TITLES[0]
    studio.install()
    from scripts.studio_sweep import install as surround
    surround(s)
    studio.select('reference')
    ref=s.copy()
    ref.name=TITLES[1]
    ref.use_fake_user=True
    ref.render.filepath='//renders/reference.png'
    ref.camera.data.passepartout_alpha=1.
    studio.select('front')
    s.render.filepath='//renders/front.png'
    for each in (studio.LIGHTS,studio.REF):
        for ob in bpy.data.collections[each].objects:
            ob.hide_render=False
            ob.hide_viewport=False
    for current,hidden in [(ref,studio.LIGHTS),(s,studio.REF)]:
        layer=current.view_layers[0].layer_collection.children
        layer[studio.LIGHTS].exclude=hidden==studio.LIGHTS
        layer[studio.REF].exclude=hidden==studio.REF
    bpy.context.view_layer.update()


def high_surface(folder,head,high):
    m=read(folder/'params.json')['material']
    mat=skin(m,folder/'albedo.png',sculpt=True)
    if m.get('epidermis'):
        from scripts.epidermis import install
        install(mat,m,sculpt=True)
    old=head.data
    bpy.data.objects.remove(head,do_unlink=True)
    if old.users==0:
        bpy.data.meshes.remove(old)
    with np.load(high/'registered.npz') as data:
        vertices=np.load(high/'portrait_sculpt.npy',mmap_mode='r')
        head=quads_mesh('Head • sculpt',vertices,data['q'],data['uv'],mat)
    head['relief']='Photo-constrained and synthesized relief baked directly into the vertices. Millimetre-scale prior.'
    head['source']=read(high/'inspection.json')['source']
    bpy.data.orphans_purge(do_recursive=True)
    bpy.context.view_layer.update()
    return head


def publish(directory,mode,selected=None):
    bpy.context.preferences.filepaths.save_version=0
    folder=Path(bpy.data.filepath).parent
    material=read(folder/'params.json')['material']
    high=CP/material.get('bake_dir','09_sculpt')
    if not material.get('rebaked'):
        raise ValueError('Publication requires the final geometry bake')
    if digest(folder/'delta.npy')!=read(high/'topology.json')['delta_sha']:
        raise ValueError('Portrait cage changed since the last verified bake')
    directory=Path(directory).resolve()
    directory.mkdir(parents=True,exist_ok=True)
    report=performance()
    head=bpy.data.objects[MAIN]
    groups(head)
    texts(folder)
    bpy.context.scene['bake_dir']=str(high.relative_to(CP))
    layout()
    if selected is not None:
        from scripts.photography import apply
        chosen=read(Path(selected))
        apply(chosen['profile'])
        if chosen.get('macro'):
            from scripts.macro_focus import apply as set_apertures
            set_apertures(chosen['macro'])
            report['focus']=chosen['macro']
        report['studio']=chosen['best']
    for label,filename in [('edit','digital_human.blend'),('sculpt','digital_human_sculpt.blend')]:
        if mode not in (label,'both'):
            continue
        if label=='sculpt':
            head=high_surface(folder,head,high)
        configure_screen(head)
        scene.save(directory/filename)
        packed=[i.name for i in bpy.data.images if i.source=='FILE' and i.packed_file]
        report.update(file=filename,version=folder.name,objects=len(bpy.data.objects),
                    quads=len(head.data.polygons),vertices=len(head.data.vertices),
                    scenes=list(bpy.data.scenes.keys()),packed=packed,
                    hair_curves=sum(len(o.data.curves) for o in bpy.data.objects if o.type=='CURVES'))
        write(directory/(label+'.json'),report)
        print('Saved',filename,report,flush=True)


if __name__=='__main__':
    args=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
    publish(args[0] if args else OUT,args[1] if len(args)>1 else 'both',args[2] if len(args)>2 else None)
