"""Compensate measured loss at the subject by changing only calibrated lamp energies."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import bpy
from scripts import scene,render,plates,probe_studio_finish as proof,diffuser_nodes
from scripts.common import read,write,digest


def save(doc):
    plan=read(doc)
    folder=doc.parent
    bpy.context.preferences.filepaths.save_version=0
    bpy.context.view_layer.update()
    start=proof.state(plan)
    if (digest(__file__)!=plan['calibration'] or plan['source']!=digest(bpy.data.filepath)
            or start['images']!=sorted(plan['images']) or digest(proof.__file__)!=plan['worker']
            or plan['shot']!=digest(render.__file__) or plan['plates']!=digest(plates.__file__)
            or plan['nodes']!=digest(diffuser_nodes.__file__) or set(plan['factors'])!=set(plan['adjust'])):
        raise ValueError('Design mismatch')
    for name,spec in plan['adjust'].items():
        lamp=bpy.data.objects[name]
        multiplier=plan['factors'][name]
        if not .8<=multiplier<=1.35:
            raise ValueError('Excessive flux compensation')
        diffuser_nodes.install(lamp,spec)
        lamp.data['uncorrected_W']=lamp.data.energy
        lamp.data['power_gain']=multiplier
        lamp.data.energy*=multiplier
    bpy.context.scene['diffusers']='Studio eye panels with smooth edges and subject-metered power adjustment. Original wattage stored on each lamp.'
    bpy.context.view_layer.update()
    current=proof.state(plan)
    asset=folder/'digital_human_studio.blend'
    scene.save(asset,pack=False)
    write(folder/'receipt.json',dict(input=digest(doc),model=digest(asset),state=current,original=start))


if __name__=='__main__':
    save(Path(sys.argv[sys.argv.index('--')+1]))
