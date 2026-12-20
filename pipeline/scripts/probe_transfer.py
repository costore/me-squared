"""Cross-lit verification of matched material candidates on the published camera."""
from pathlib import Path
import bpy
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.common import read,write,digest
from scripts import scene
from scripts.frequency import projection
from scripts.plates import border
from scripts.build_skin_material import MAIN


def adjust():
    tree=bpy.data.objects[MAIN].data.materials[0].node_tree
    albedo=tree.nodes['base_color']
    relief=tree.nodes['micro_normal']
    root,micro=albedo.image,relief.image
    shift=tree.nodes.new('ShaderNodeVectorMath')
    shift.operation='ADD'
    wire=tree.nodes['Detail + pores'].inputs[2]
    tree.links.new(wire.links[0].from_socket,shift.inputs[0])
    tree.links.new(shift.outputs[0],wire)
    cache={}
    def image(source,default):
        if not source:
            return default
        if source['sha'] not in cache:
            if digest(source['file'])!=source['sha']:
                raise ValueError('Changed transfer map')
            data=bpy.data.images.load(source['file'])
            data.colorspace_settings.name=default.colorspace_settings.name
            cache[source['sha']]=data
        return cache[source['sha']]
    def change(row):
        albedo.image=image(row.get('albedo'),root)
        relief.image=image(row.get('normal'),micro)
        x,y=row.get('shift',[0.,0.])
        shift.inputs[1].default_value=(x*.5,y*.5,0.)
        tree.update_tag()
        bpy.context.view_layer.update()
    return change


def run(folder):
    path=folder/'plan.json'
    job=read(path)
    if digest(bpy.data.filepath)!=job['source']:
        raise ValueError('Wrong transfer portrait')
    device=scene.device()
    s=bpy.context.scene
    change=adjust()
    opt=job['opt']
    s.cycles.samples=opt['probe_samples']
    s.cycles.seed=job['seed']
    s.cycles.use_adaptive_sampling=False
    r=s.render
    r.use_border=True
    r.use_crop_to_border=True
    r.use_persistent_data=True
    r.resolution_percentage=100
    r.image_settings.color_mode='RGB'
    r.image_settings.color_depth='16'
    w,h,crop=projection(job['size'],job['box'],opt['zoom'])
    r.resolution_x=w
    r.resolution_y=h
    left,bottom,right,top=border(w,h,crop)
    r.border_min_x,r.border_min_y=0.,0.
    r.border_max_x,r.border_max_y=right,top
    r.border_min_x,r.border_min_y=left,bottom
    proofs=[]
    for j,source in enumerate(job['lights']):
        if j:
            for obj in s.objects:
                if obj.type=='LIGHT' or obj.get('lighting_only'):
                    obj.hide_render=True
            scene.environment(.18)
            scene.area('Raking light %d'%j,source,opt['focus'],opt['diameter'],opt['light_power'],group='Study')
        for i,row in enumerate(job['steps']):
            target=folder/('L%d_%02d.png'%(j,i))
            record=target.with_suffix('.json')
            key=dict(source=digest(path),index=i,light=j)
            if not (target.exists() and record.exists() and
                    read(record)==dict(key,sha=digest(target))):
                change(row)
                tmp=target.with_suffix('.partial.png')
                scene.render(tmp)
                tmp.replace(target)
                write(record,dict(key,sha=digest(target)))
            proofs.append(read(record))
            print('Transfer',j,i,flush=True)
    write(folder/'results.json',dict(job=digest(path),frames=proofs,device=device))


if __name__=='__main__':
    run(Path(sys.argv[sys.argv.index('--')+1]))
