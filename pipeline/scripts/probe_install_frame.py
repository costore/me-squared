"""Swap five local mesh datablocks, preserving object names and both scenes."""
from pathlib import Path
import sys,hashlib,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy,numpy as np
from scripts import accessory as ac,scene
from scripts.spectacle_contacts import current,inspect
from scripts.common import read,write,digest


def protected():
    s=bpy.context.scene
    sha=hashlib.sha256()
    def add(*args):
        sha.update(json.dumps(args,ensure_ascii=False,allow_nan=False).encode())
    def field(seq,key,n,dtype):
        data=np.empty(len(seq)*n,dtype=dtype)
        seq.foreach_get(key,data)
        sha.update(data.tobytes())
    hairs=0
    objects=0
    for o in sorted(bpy.data.objects,key=lambda o:o.name):
        add(o.name,o.type,np.asarray(o.matrix_world).tolist(),o.hide_render)
        if o.name in ac.CHANGED:
            continue
        objects+=1
        m=o.data
        if o.type=='CAMERA':
            add(m.lens,m.dof.use_dof,m.dof.focus_distance,m.dof.aperture_fstop,m.shift_x,m.shift_y)
        elif o.type=='LIGHT':
            add(m.type,m.energy,list(m.color))
        elif o.type in ('MESH','CURVES'):
            add([x.name if x else None for x in m.materials])
            if o.type=='MESH':
                field(m.vertices,'co',3,'f')
                field(m.loops,'vertex_index',1,'i')
                field(m.polygons,'loop_start',1,'i')
                field(m.polygons,'material_index',1,'i')
                for uv in m.uv_layers:
                    field(uv.data,'uv',2,'f')
                if m.shape_keys:
                    for key in m.shape_keys.key_blocks:
                        add(key.name,key.value)
                        field(key.data,'co',3,'f')
            else:
                add(len(m.curves))
                hairs+=len(m.curves)
                field(m.points,'position',3,'f')
                field(m.points,'radius',1,'f')
    packed=[]
    for i in sorted(bpy.data.images,key=lambda i:i.name):
        if i.source=='FILE':
            if not i.packed_file:
                raise ValueError('An unpacked reference remains')
            add(i.name,hashlib.sha256(i.packed_file.data).hexdigest())
            packed.append(i.name)
    views=[]
    for scn in sorted(bpy.data.scenes,key=lambda x:x.name):
        v=scn.view_settings
        add(scn.name,scn.camera.name,v.view_transform,v.look,v.exposure,v.gamma,
              [(g.name,g.exclude) for g in scn.view_layers[0].layer_collection.children])
        views.append(scn.name)
    return dict(protected=objects,snapshot=sha.hexdigest(),packed=len(packed),hairs=hairs,
         head_faces=len(bpy.data.objects['Head • portrait'].data.polygons),views=views,version=s['version'])


def compare(record):
    ac.invariants(record['protected'],protected())
    if len(bpy.data.scenes)!=2 or bpy.context.scene.name!='01 • Portrait':
        raise ValueError('Expected both camera rigs')
    for k in ac.CHANGED:
        m=bpy.data.objects[k].data
        if [x.name for x in m.materials]!=record['materials'][k]:
            raise ValueError('Changed optical finish '+k)


def install(original,before,after,plan):
    if digest(bpy.data.filepath)!=plan['original']:
        raise ValueError('Changed base asset')
    frame,provenance=current()
    match=ac.match(frame,before)
    previous=inspect(frame)
    if not previous['closed'] or len(previous['unintended'])!=3 or previous['missing']:
        raise ValueError('Unrecognised reference frame')
    snapshot=protected()
    ac.invariants(snapshot,snapshot)
    names=ac.approved(before,after)
    with bpy.data.libraries.load(str(original),link=False) as (catalog,added):
        if not set(names).issubset(catalog.objects):
            raise ValueError('Missing donor endpiece')
        added.objects=names.copy()
    imported=list(added.objects)
    for item in list(bpy.data.libraries):
        if not item.users_id and Path(item.filepath).resolve()==original.resolve():
            bpy.data.libraries.remove(item)
    info={}
    for key,donor in zip(names,imported,strict=True):
        member=bpy.data.objects[key]
        if donor.type!='MESH' or not donor.name.startswith(key) or not np.array_equal(
                donor.matrix_world,member.matrix_world) or member.modifiers or donor.modifiers:
            raise ValueError('Unregistered donor part '+key)
        old=member.data
        label=old.name
        member.data=donor.data
        bpy.data.objects.remove(donor,do_unlink=True)
        if old.users==0:
            bpy.data.meshes.remove(old)
            member.data.name=label
        info[key]=[m.name for m in member.data.materials]
    for s in bpy.data.scenes:
        s['Spectacle revision']=ac.OPT['donor']
    title=bpy.data.texts.new('Optional frame • 237.txt')
    title.write('可选装配版。头部、眼睛、毛发与两套摄影场景沿用第 234 版。\n'
          '已替换鼻梁、左/右铰链和转轴。外观及装配细节含推断。\n'
          '同机位整脸选择仍采用第 234 版。这里的可选镜架用于检查部件关系。\n'
          'Only the bridge, both hinge plates and pivot pins were swapped.\n'
          'This alternative is not the winner of the full-portrait identity evaluation.\n')
    bpy.context.view_layer.update()
    detail=dict(original=provenance,protected=snapshot,match=match,materials=info,
                 previous=previous['unintended'],replacement=names)
    compare(detail)
    return detail


def portrait(s,settings):
    scene.device()
    s.cycles.seed=settings['seed']
    s.cycles.use_animated_seed=False
    s.cycles.samples=settings['spp']
    s.cycles.use_adaptive_sampling=False
    s.cycles.use_denoising=True
    s.cycles.denoiser='OPENIMAGEDENOISE'
    s.render.resolution_percentage=100
    s.render.resolution_x=settings['width']
    s.render.resolution_y=settings['height']
    s.render.image_settings.color_depth='16'
    s.render.image_settings.color_mode='RGB'
    s.render.image_settings.file_format='PNG'
    s.render.use_border=False
    bpy.context.view_layer.update()


def control(folder):
    plan=read(folder/'recipe.json')
    info=read(folder/'build.json')['detail']
    if (plan['original']!=digest(bpy.data.filepath) or plan['worker']!=digest(__file__)
            or plan['config']!=ac.OPT):
        raise ValueError('Inconsistent control rig')
    ac.invariants(info['protected'],protected())
    state,_=current()
    ac.match(state,ac.sources()[2])
    test=inspect(state)
    portrait(bpy.context.scene,ac.OPT['pair'])
    dest=folder/'control.partial.png'
    scene.render(dest)
    dest.replace(folder/'control.png')
    write(folder/'control.json',dict(model=plan['original'],photo=digest(folder/'control.png'),
          scene=info['protected'],connections=test,recipe=digest(folder/'recipe.json')))


if __name__=='__main__':
    control(Path(sys.argv[sys.argv.index('--')+1]))
