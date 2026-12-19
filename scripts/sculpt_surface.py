"""Evaluate the actual revised portrait cage and audit self-contact in Blender."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
import numpy as np
from mathutils.bvhtree import BVHTree
from scripts import scene
from scripts.build_skin_material import MAIN
from scripts.common import CP,CONFIG,write,digest
from scripts.surfaces import evaluate


def intersections(head):
    vertices=np.empty(len(head.data.vertices)*3,dtype='f')
    head.data.shape_keys.key_blocks[-1].data.foreach_get('co',vertices)
    faces=np.empty(len(head.data.loops),np.int32)
    head.data.loops.foreach_get('vertex_index',faces)
    v=vertices.reshape(-1,3)
    q=faces.reshape(-1,4)
    tree=BVHTree.FromPolygons(v.tolist(),q.tolist(),epsilon=0.)
    bad=[(a,b) for a,b in tree.overlap(tree) if a<b and not set(q[a]).intersection(q[b])]
    loc=v[q[[a for a,b in bad]]].mean(axis=1)@scene.BASIS*1000
    return dict(non_neighbor_intersections=len(bad),first_pairs=bad[:30],first_locations_mm=loc[:24],
                method='BVH triangle intersections of non-adjacent posed control quads, excluding shared vertices')


def build(variant=None):
    design=Path(bpy.data.filepath).parent
    if variant:
        design=Path(variant).resolve()
    out=design/'high' if variant else CP/'09_sculpt'
    out.mkdir(parents=True,exist_ok=True)
    head=bpy.data.objects[MAIN]
    head.modifiers.clear()
    if variant:
        v=np.load(CP/'04_surface/view0_level1.npz')['v']
        key=head.data.shape_keys.key_blocks['Photo expression']
        delta=np.load(design/'delta.npy')
        key.data.foreach_set('co',(scene.world(v).astype('f')+scene.world(delta).astype('f')).ravel())
        key.value=1.
        head.data.update()
        head.data.shape_keys.update_tag()
        bpy.context.view_layer.update()
    audit=intersections(head)
    audit.update(low_vertices=len(head.data.vertices),low_faces=len(head.data.polygons),source=design.name,
                 delta_sha=digest(design/'delta.npy'))
    write(out/'inspection.json',audit)
    print('Unconnected intersections',audit['non_neighbor_intersections'],flush=True)
    level=CONFIG['sculpt']['levels']-CONFIG['sculpt']['animation_levels']
    v,n,q,uv=evaluate(head,level)
    assert q.shape[0]==len(head.data.polygons)*4**level
    np.savez(out/'registered.npz',v=v,n=n,q=q,uv=uv)
    print('Final reference surface',v.shape,q.shape,flush=True)


if __name__=='__main__':
    build(sys.argv[sys.argv.index("--")+1] if "--" in sys.argv else None)
