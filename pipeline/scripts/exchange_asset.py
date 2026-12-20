"""Make an editable document of an actual glTF import in the source studio."""
from pathlib import Path
import bpy,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.common import read,digest
from scripts.probe_exchange import imported_shell
from scripts.render import TITLES,MAIN,GROOM


def pack(request):
    spec=read(request)
    glb=Path(spec['glb'])
    if digest(bpy.data.filepath)!=spec['hashes']['native'] or digest(glb)!=spec['hashes']['imported']:
        raise ValueError('Exchange source has changed')
    groups={o.name:list(o.users_collection) for o in bpy.data.objects}
    base=set(bpy.data.objects)
    meshes,frames=imported_shell(glb)
    port=[o for o in bpy.data.objects if o not in base]
    retire={o for o in base if o.name.startswith('old • ')}
    # Keep camera and light parents if a studio uses shared reference empties.
    for other in base-retire:
        if other.parent in retire:
            mat=other.matrix_world.copy()
            other.parent=None
            other.matrix_world=mat
    for obj in port:
        into=groups.get(obj.name)
        if obj.name.startswith('Fibres • '):
            into=[bpy.data.collections[GROOM]]
        if into:
            for layer in list(obj.users_collection):
                layer.objects.unlink(obj)
            for layer in into:
                layer.objects.link(obj)
    for frame in frames:
        frame.hide_render=False
    for obj in retire:
        bpy.data.objects.remove(obj,do_unlink=True)
    for title in TITLES:
        scene=bpy.data.scenes[title]
        scene['Portable SHA-256']=spec['hashes']['imported']
        scene['Studio SHA-256']=spec['hashes']['native']
    bpy.context.window.scene=bpy.data.scenes[TITLES[0]]
    bpy.context.view_layer.update()
    bpy.ops.object.select_all(action='DESELECT')
    head=bpy.data.objects[MAIN]
    bpy.context.view_layer.objects.active=head
    head.select_set(True)
    bpy.data.texts['Credits.txt'].use_fake_user=True
    bpy.data.orphans_purge(do_recursive=True)
    bpy.ops.file.pack_all()
    if any(x.source=='FILE' and x.users and not x.packed_file for x in bpy.data.images):
        raise ValueError('External data in imported trial')
    bpy.context.preferences.filepaths.save_version=0
    path=request.parent/'roundtrip.blend'
    status=bpy.ops.wm.save_as_mainfile(filepath=str(path),compress=True,check_existing=False)
    if 'FINISHED' not in status:
        raise ValueError('No round-trip file')
    print('Archived',meshes,path,flush=True)


if __name__=='__main__':
    pack(Path(sys.argv[sys.argv.index('--')+1]).resolve())
