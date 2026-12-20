"""Build distinct photographic scenes that reference one editable portrait and one groom."""
from pathlib import Path
import sys,re,json,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,bpy
from scripts import scene,studio,shaft_flow,probe_limbal_tint as limbus,probe_follicle_finish as follicle
from scripts.common import ROOT,read,write,digest
from scripts.build_skin_material import MAIN
from scripts.publish import TITLES

CAMERAS='06 • Camera'
START='00 • 开始使用.txt'


def base(label):
    return re.sub(r'\.\d{3}$','',label)


def images():
    table={}
    for im in bpy.data.images:
        if im.source!='FILE':
            continue
        if not im.packed_file or im.library:
            raise ValueError('Unpacked or linked image '+im.name)
        table[im.name]=dict(sha=hashlib.sha256(im.packed_file.data).hexdigest(),space=im.colorspace_settings.name,
                            size=list(im.size))
    return table


def main_lamps(s):
    return {q.name:q for q in s.view_layers[0].objects if q.type=='LIGHT' and not q.hide_render}


def treat(changes):
    detail={}
    if 'hair' in changes:
        plan=changes['hair']
        detail['hair']=shaft_flow.control(plan['data'])(plan['index'])
    for side in 'RL':
        detail[side]=limbus.fit(side,changes['sclera'])
    if 'eyelash' in changes:
        spec=changes['eyelash']
        follicle.skin(spec)
        follicle.shaft(spec)
        detail['eyelash']=spec['params']
    if 'lamp' in changes:
        rig=main_lamps(bpy.data.scenes[TITLES[1]])
        for name,value in changes['lamp'].items():
            if not name.startswith('Recovered • ') or not .4<=value<=1.62:
                raise ValueError('Unknown reference fixture')
            rig[name].data.energy*=value
        detail['photographic']=changes['lamp']
    bpy.context.view_layer.update()
    return detail


def ready_camera(shot,s,key):
    cfg=shot['settings']['assignments'][key]
    label=cfg['title']
    code=label[:2]
    s.name=label
    s.use_fake_user=True
    s.render.filepath='//work/'+key+'.png'
    s.render.engine='CYCLES'
    s.render.image_settings.file_format='PNG'
    s.render.image_settings.color_mode='RGB'
    s.render.image_settings.color_depth='16'
    s.render.film_transparent=False
    s.render.use_border=s.render.use_crop_to_border=False
    s.render.resolution_percentage=100
    s.render.resolution_x,s.render.resolution_y=cfg['frame']
    s.cycles.samples=cfg['samples']
    s.cycles.use_denoising=True
    s.cycles.denoiser='OPENIMAGEDENOISE'
    s.cycles.device='GPU'
    s.camera.name='Camera '+label
    s.camera.data.name='Lens '+label
    s.camera.data.passepartout_alpha=1.
    s.world.name='World '+label
    s['Shot']=key
    s['说明']=cfg['note']
    s['Eyewear']='On' if cfg['glasses'] else 'Excluded in this scene'
    if s.camera not in list(s.objects):
        raise ValueError('Missing lens')
    s.view_layers[0].layer_collection.children['05 • Spectacles'].exclude=not cfg['glasses']


def endpoint(shot,s,key,shared):
    cfg=shot['settings']['assignments'][key]
    code=cfg['title'][:2]
    number=cfg['take']
    if number in ('skin','right90'):
        s.camera=next(q for q in s.objects if base(q.name)=='Portrait • '+number)
        if number=='skin':
            s.camera.data.sensor_fit='HORIZONTAL'
            s.camera.data.sensor_width=36.
    chosen=s.camera
    light=studio.REF if number=='reference' else studio.LIGHTS
    rig=None
    for item in list(s.collection.children):
        if base(item.name)==light:
            rig=item
        elif item not in shared.values():
            s.collection.children.unlink(item)
    if rig is None:
        raise ValueError('Absent light rig '+key)
    for item in shared.values():
        if item not in list(s.collection.children):
            s.collection.children.link(item)
    # Each scene owns its lamps, optical sweep, world and camera. No copies of the face survive.
    slot=bpy.data.collections.new(CAMERAS+' '+code)
    slot.objects.link(chosen)
    s.collection.children.link(slot)
    s.camera=chosen
    rig.name='07 • Lights '+code
    s.view_layers[0].layer_collection.children[rig.name].exclude=False
    ready_camera(shot,s,key)


def load_plate(shot,key):
    ref=shot['rigs'][shot['settings']['assignments'][key]['take']]
    model=ROOT/ref['source']
    if digest(model)!=ref['sha']:
        raise ValueError('Unknown portrait setup')
    with bpy.data.libraries.load(str(model),link=False) as (source,data):
        if TITLES[0] not in source.scenes:
            raise ValueError('No portrait lighting')
        data.scenes=[TITLES[0]]
    return data.scenes[0]


def purify(catalog):
    # Remove all geometry imported as dependencies of a photographic setup.
    bpy.data.orphans_purge(do_local_ids=True,do_linked_ids=True,do_recursive=True)
    for im in list(bpy.data.images):
        if im.source!='FILE' or im.name in catalog:
            continue
        if not im.packed_file:
            raise ValueError('Library dependency '+im.name)
        key=hashlib.sha256(im.packed_file.data).hexdigest()
        match=next((k for k,row in catalog.items() if row['sha']==key and row['space']==im.colorspace_settings.name),None)
        if not match:
            raise ValueError('Unexpected photographic asset '+im.name)
        im.user_remap(bpy.data.images[match])
        bpy.data.images.remove(im)
    bpy.data.orphans_purge(do_local_ids=True,do_linked_ids=True,do_recursive=True)


def drop_imports():
    # Appending a local Scene can leave a Library ID in memory until the next save.
    imports=tuple(bpy.data.libraries)
    if not imports:
        return
    owners=bpy.data.user_map()
    linked=[q for q in owners if q.library is not None]
    used=[(lib.name, [item.name for item in owners.get(lib,())]) for lib in imports if owners.get(lib)]
    print('Imports',[(lib.name,lib.users) for lib in imports],len(linked),'linked IDs',flush=True)
    if linked or used:
        raise ValueError('External dependencies '+str((used,[(q.name,q.library.name) for q in linked[:6]])))
    bpy.data.batch_remove(ids=imports)


def fingerprint(subject):
    sha=hashlib.sha256()
    def data(seq,key,dims):
        buf=np.empty(len(seq)*dims,'f')
        seq.foreach_get(key,buf)
        sha.update(buf.tobytes())
    for key,item in sorted(subject.items()):
        sha.update(key.encode('utf-8'))
        for obj in sorted(item.objects,key=lambda v:v.name):
            sha.update(obj.name.encode('utf-8'))
            sha.update(np.array(obj.matrix_world,'f').tobytes())
            if obj.type=='MESH':
                mesh=obj.data
                data(mesh.vertices,'co',3)
                if mesh.shape_keys:
                    for state in mesh.shape_keys.key_blocks:
                        data(state.data,'co',3)
            if obj.type=='CURVES':
                for k,v,n in [('position','vector',3),('radius','value',1),('Rest position offset','vector',3)]:
                    data(obj.data.attributes[k].data,v,n)
    return sha.hexdigest()


def inventory(cfg):
    shared={k:bpy.data.collections[k] for k in cfg['subject']}
    subject=[v for q in shared.values() for v in q.objects]
    head=bpy.data.objects[MAIN]
    lash=bpy.data.objects['Eyelashes']
    if (len(subject)!=len(set(subject)) or len(head.data.polygons)!=56136 or
        head.data.shape_keys.key_blocks['Photo expression'].value!=1. or lash.hide_render or
        len([q for q in bpy.data.objects if q.type=='CURVES'])!=5 or len(bpy.data.libraries)
        or len(bpy.data.scenes)!=len(cfg['assignments']) or len(bpy.data.cameras)!=len(bpy.data.scenes)
        or len(bpy.data.worlds)!=len(bpy.data.scenes)):
        raise ValueError('Inconsistent shared head '+str((len(subject),len(bpy.data.libraries),len(bpy.data.scenes),
               len(bpy.data.cameras),len(bpy.data.worlds),len([q for q in bpy.data.objects if q.type=='CURVES']))))
    rows={}
    exposures=set()
    stamp=fingerprint(shared)
    n=len(images())
    initial=bpy.context.scene
    for key,rule in cfg['assignments'].items():
        s=bpy.data.scenes[rule['title']]
        bpy.context.window.scene=s
        bpy.context.view_layer.update()
        actual=[q for q in s.objects if q in subject]
        groups=sorted(q.name for q in s.collection.children if q in shared.values())
        layer=s.view_layers[0]
        graph=layer.depsgraph
        graph.update()
        def transform(obj):
            # Only one scene is synchronized back to original .matrix_world in background mode.
            pose=np.array(obj.evaluated_get(graph).matrix_world)
            if (obj.parent or obj.constraints or not np.allclose(pose,np.array(obj.matrix_basis),atol=1e-6)
                   or abs(np.linalg.det(pose[:3,:3]))<1e-7):
                raise ValueError('Expected unparented physical lens or lamp '+obj.name)
            return pose.tolist()
        lenses=[q for q in s.objects if q.type=='CAMERA']
        lights=main_lamps(s)
        if (lenses!=[s.camera] or set(actual)!=set(subject) or s.use_nodes or not s.use_fake_user or
            any(q in exposures for q in lights.values()) or s['Shot']!=key):
            raise ValueError('The linked cameras, head and lights changed in '+key)
        exposures.update(lights.values())
        rows[key]=dict(camera=s.camera.name,groups=groups,subject=len(subject),
            visible=sum(q.name in layer.objects and not q.hide_render for q in subject),
            frame=[s.render.resolution_x,s.render.resolution_y],world=s.world.name,
            lens=s.camera.data.lens,focus=s.camera.data.dof.focus_distance,aperture=s.camera.data.dof.aperture_fstop,
            matrix=transform(s.camera),sensor=[s.camera.data.sensor_fit,s.camera.data.sensor_width,s.camera.data.sensor_height],
            dof=s.camera.data.dof.use_dof,seed=s.cycles.seed,threshold=s.cycles.adaptive_threshold,lights={k:dict(energy=q.data.energy,
             colour=list(q.data.color),pose=transform(q)) for k,q in sorted(lights.items())},
            body=stamp,textures=n,glasses=not layer.layer_collection.children['05 • Spectacles'].exclude,
            samples=s.cycles.samples,response=[s.view_settings.view_transform,s.view_settings.look,
                s.view_settings.exposure,s.view_settings.gamma])
    bpy.context.window.scene=initial
    bpy.context.view_layer.update()
    return rows


def notes(cfg):
    for k in ['Read me.txt','Optional frame • 237.txt','Fit.json']:
        if k in bpy.data.texts:
            bpy.data.texts[k].name='Archive • '+k
    text=bpy.data.texts.new(START)
    text.use_fake_user=True
    text.write('静态人像   |   机位与编辑\n\n')
    text.write('所有场景共享同一头部、眼球和毛发。用顶栏的场景下拉框切换机位，F12 渲染。\n')
    text.write('查看材质与折射请用 Cycles。编辑时使用实体模式便于检查形状。\n')
    text.write('灯光、相机和背景按场景分开。无镜场景单独排除 05 • Spectacles。\n\n')
    for info in cfg['assignments'].values():
        text.write(info['title']+'   '+info['note']+'\n')
    text.write('\n头部为 Head • portrait，表情参数 Photo expression 为 1 时匹配原照，0 为估计的中性形状。\n')
    text.write('保留 Rest position offset 和附着节点。Gaze.R 与 Gaze.L 分别控制眼球。\n')
    text.write('单张正面照片提供的证据有限。未见的头顶、后脑、口腔、耳部深度与镜架内侧为推断。\n')
    text.write('镜架使用第 237 版，头部来自第 234 版。Archive 文本保存先前记录，当前设置以本页为准。\n')
    text.write('模型、耳部与环境素材的使用条件见文件内署名及项目的 LICENSES.md。\n')


def open_view(scene):
    bpy.context.window.scene=scene
    bpy.context.view_layer.update()
    bpy.context.view_layer.objects.active=bpy.data.objects[MAIN]
    for view in bpy.context.screen.areas:
        if view.type=='VIEW_3D':
            room=view.spaces.active
            room.use_local_camera=False
            room.camera=scene.camera
            room.overlay.show_relationship_lines=False
            room.overlay.show_extras=False
            room.overlay.show_floor=False
            room.shading.type='SOLID'
            room.shading.color_type='TEXTURE'
            room.region_3d.view_perspective='CAMERA'
            room.region_3d.view_camera_zoom=4.
            room.region_3d.view_camera_offset=(0.,0.)


def build(doc):
    info=read(doc)
    cfg=info['settings']
    if (digest(bpy.data.filepath)!=info['body']['sha'] or
        any(digest(ROOT/'scripts'/(name+'.py'))!=sha for name,sha in info['workers'].items())):
        raise ValueError('Changed portfolio inputs')
    original,match=[bpy.data.scenes[k] for k in TITLES]
    shared={key:bpy.data.collections[key] for key in cfg['subject']}
    changes=treat(info['change'])
    pack=images()
    expected=fingerprint(shared)
    endpoint(info,match,'match',shared)
    endpoint(info,original,'profile',shared)
    bpy.context.view_layer.update()
    for key in cfg['assignments']:
        if key in ['profile','match']:
            continue
        s=load_plate(info,key)
        endpoint(info,s,key,shared)
        bpy.context.view_layer.update()
        purify(pack)
        print('Scene',s.name,'loaded',len(bpy.data.objects),'objects',len(bpy.data.images),'images',flush=True)
    drop_imports()
    notes(cfg)
    first=cfg['assignments']['feature']['title']
    open_view(bpy.data.scenes[first])
    rows=inventory(cfg)
    if pack!=images() or fingerprint(shared)!=expected:
        raise ValueError('Imported lights changed the body')
    bpy.context.preferences.filepaths.save_version=0
    model=doc.parent/'portrait.blend'
    scene.save(model,pack=False)
    bpy.ops.wm.open_mainfile(filepath=str(model),load_ui=False,use_scripts=False)
    bpy.context.view_layer.update()
    reopened=inventory(cfg)
    if (bpy.context.scene.name!=first or images()!=pack or reopened!=rows or
         any(t.use_module for t in bpy.data.texts)):
        write(doc.with_name('scene-diff.json'),dict(before=rows,reopen=reopened))
        diff={key:[k for k,v in row.items() if v!=reopened[key][k]] for key,row in rows.items()}
        raise ValueError('Reopening changed the collection '+str((bpy.context.scene.name,images()==pack,diff)))
    write(doc.with_name('sealed.json'),dict(source=digest(doc),asset=digest(model),pack=pack,shots=rows,
         textures=len(pack),changes=changes,body=expected))


if __name__=='__main__':
    build(Path(sys.argv[sys.argv.index('--')+1]))
