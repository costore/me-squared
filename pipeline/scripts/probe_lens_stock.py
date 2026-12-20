"""Isolate projected metal, edge finish, surface normal and shadow in Cycles."""
from pathlib import Path
import bpy,sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.probe_relay import study
from scripts.lens_stock import interfaces
from scripts import scene


def shell_data(ob,n,rings,stock):
    m=ob.data
    if (len(m.vertices)!=2*n*rings or len(m.materials)!=1 or
        len(m.polygons)!=(2*rings-1)*n+2 or m.has_custom_normals):
        raise ValueError('Unexpected lens construction '+ob.name)
    q=np.array([list(p.vertices) for p in list(m.polygons)[:-2]],int)
    marks,wall=interfaces(q,n,rings)
    lookup={tuple(sorted(e.vertices)):e.index for e in m.edges}
    selected=np.array([lookup[k] for k in marks])
    keep=np.empty(len(m.edges),bool)
    m.edges.foreach_get('use_edge_sharp',keep)
    sharp=keep.copy()
    sharp[selected]=True
    mat=np.zeros(len(m.polygons),np.int32)
    mat[:-2]=wall
    m.materials.append(stock)
    def adjust(mark,grind):
        m.edges.foreach_set('use_edge_sharp',sharp if mark else keep)
        m.polygons.foreach_set('material_index',mat if grind else np.zeros_like(mat))
        m.update()
        return dict(sharp=int(sharp.sum() if mark else keep.sum()),edge_faces=int(wall.sum()) if grind else 0)
    return adjust


def controller(plan):
    config=plan['settings']
    parts={'wire':'Eyewire','bevel':'Inner bevel','optics':'Lens'}
    groups={k:[bpy.data.objects[name+'.'+side] for side in 'RL'] for k,name in parts.items()}
    state={ob.name:(ob.hide_render,ob.visible_shadow) for items in groups.values() for ob in items}
    stock=scene.simple('Uncoated ground edge',(.75,.78,.74),config['ground_roughness'],.50)
    bsdf=stock.node_tree.nodes['Principled BSDF']
    bsdf.inputs['IOR'].default_value=1.475
    bsdf.inputs['Transmission Weight'].default_value=config['ground_transmission']
    rings,n=plan['lens_dims'][2:4]
    finish=[shell_data(o,n,rings,stock) for o in groups['optics']]
    def test(trial):
        key=trial['params']
        for part,items in groups.items():
            for obj in items:
                hidden,cast=state[obj.name]
                obj.hide_render=hidden or key==part+'_hidden'
                obj.visible_shadow=cast and key!=part+'_shadow'
        detail=[edit(key in ('split_normals','grind'),key=='grind') for edit in finish]
        bpy.context.view_layer.update()
        return dict(settings=key,lenses=detail,original=state,
             hidden=[o.name for group in groups.values() for o in group if o.hide_render],
             not_casting=[o.name for group in groups.values() for o in group if not o.visible_shadow])
    return test


if __name__=='__main__':
    study(Path(sys.argv[sys.argv.index('--')+1]).resolve(),controller)
