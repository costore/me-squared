"""Render once from the native objects, or from imported geometry in their exact studio."""
from pathlib import Path
import sys
import bpy
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.common import read,write,digest
from scripts.render import shot,still,GLASSES,MAIN,TITLES


def imported_shell(glb):
    """Retain cameras, environment, lighting and cards, with no original subject visible."""
    tag=bpy.data.collections[GLASSES]
    frames={o.name for o in tag.objects if o.type=='MESH'}
    ref=set(bpy.data.objects)
    for obj in ref:
        if obj.type in ('MESH','EMPTY','CURVES','CURVE','ARMATURE') and not obj.get('lighting_only'):
            obj.name='old • '+obj.name
            obj.hide_render=True
    if 'FINISHED' not in bpy.ops.import_scene.gltf(filepath=str(glb)):
        raise ValueError('Import rejected')
    loaded=[o for o in bpy.data.objects if o not in ref]
    group=bpy.data.collections.new('Exchange QA')
    for name in TITLES:
        bpy.data.scenes[name].collection.children.link(group)
    for obj in loaded:
        for c in list(obj.users_collection):
            c.objects.unlink(obj)
        group.objects.link(obj)
    names={o.name for o in loaded if o.type=='MESH'}
    if MAIN not in names or not frames or not frames<=names:
        raise ValueError('Missing head or spectacles '+str(sorted(frames-names)))
    if any(o.hide_render or not o.data.materials for o in loaded if o.type=='MESH'):
        raise ValueError('Hidden or empty imported object')
    bpy.context.view_layer.update()
    return len(names),[o for o in loaded if o.name in frames]


def render(doc,role):
    spec=read(doc)
    if (role not in ('native','imported') or digest(bpy.data.filepath)!=spec['hashes']['native']
            or digest(spec['glb'])!=spec['hashes']['imported']):
        raise ValueError('Unexpected comparison source')
    directory=doc.parent/role
    opt=spec['settings']
    meshes=None
    frames=[]
    if role=='imported':
        meshes,frames=imported_shell(Path(spec['glb']))
    key=digest(doc)
    for label,edge in opt['shots'].items():
        path=directory/(label+'.png')
        meta=path.with_suffix('.json')
        if path.is_file() and meta.is_file():
            recorded=read(meta)
            if recorded.get('request')==key and recorded.get('image_sha')==digest(path):
                continue
        for obj in frames:
            obj.hide_render=label.startswith('bare_') or label in ('eye','skin')
        with shot(label,edge,opt['samples']) as s:
            s.cycles.seed=opt['seed']
            s.cycles.use_animated_seed=False
            bpy.context.view_layer.update()
            if role=='imported' and bpy.data.objects[MAIN] not in set(bpy.context.view_layer.objects):
                raise ValueError('The GLB head is not visible on this layer')
            still(s,path)
            image=s.render.image_settings
            write(meta,dict(read(meta),image_sha=digest(path),render_role=role,request=key,seed=s.cycles.seed,
                  source_scene=spec['hashes']['native'],source_sha=spec['hashes'][role],
                  look=s.view_settings.look,exposure=s.view_settings.exposure,
                  image_settings=[image.file_format,image.color_mode,image.color_depth]))
    write(directory/'complete.json',dict(role=role,request=key,meshes=meshes,frame_count=len(frames)))


if __name__=='__main__':
    doc,role=sys.argv[sys.argv.index('--')+1:]
    render(Path(doc),role)
