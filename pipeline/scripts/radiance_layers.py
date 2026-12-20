"""Split the real reference camera's lamps. Hold the lens and corneal reflection sources fixed."""
from . import radiance_scan as scan,incident_layers as il
from .common import ROOT,CP,OUT,read,write,digest
from .journal import signature
from .regions import srgb,linear
import numpy as np

OPT=read(ROOT/'configs/radiance-layers.json')
PAGE=scan.il.INDEX/'fixtures'


def variable(labels):
    result=[]
    for key,value in labels.items():
        if value is not None and value!='WORLD':
            if not value.startswith('Recovered • '):
                raise ValueError('Never adjust an eyelight or a reflected panel')
            result.append(key)
    if not result or list(labels.values()).count('WORLD')!=1 or list(labels.values()).count(None)!=1:
        raise ValueError('Missing camera or environment response')
    return result


def register(lamps):
    groups=il.assignments(lamps)
    variable(groups)
    return groups


def display(x,parameters):
    if parameters['transform']!='Standard' or parameters['look']!='None':
        raise ValueError('Unmodelled response curve')
    return np.clip(srgb(x*2.**parameters['exposure']),0.,1.)**(1./parameters['gamma'])


def scene_linear(rgb,parameters):
    return linear(rgb**parameters['gamma'])/(2.**parameters['exposure'])


def basis(repeat=False):
    from .runtime import blender
    from .production_batches import preferred,on
    original=read(OUT/'edit.json')
    if (digest(OUT/'digital_human.blend')!=original['sha'] or original['version']!=scan.OPT['subject']):
        raise ValueError('Unregistered edit')
    coeff=read(CP/'feedback'/original['version']/'params.json')['light']['calibrated']
    pose=read(CP/'03_relief/fit.json')['cameras'][0]
    labels=register(coeff)
    script=lambda name:digest(ROOT/'scripts'/(name+'.py'))
    settings=OPT['replay'] if repeat else {k:OPT[k] for k in OPT['replay']}
    request=dict(source=original['sha'],worker=script('probe_radiance_layers'),frame=script('probe_ambient_portrait'),
        layers=script('probe_layers'),settings=settings,sources=labels,size=[pose['width'],pose['height']],
        response=original['camera_response']['effective'],design=coeff)
    root=scan.WORK/'fixtures'/signature(None,request,[])[:15]
    doc=root/'spec.json'
    if not doc.is_file():
        write(doc,request)
    if read(doc)!=request:
        raise ValueError('Different lamps')
    name='groups.json'
    if not (root/name).is_file():
        def render(tag):
            blender('Matched light probe '+tag,'probe_radiance_layers',root,
                file=OUT/'digital_human.blend',log=root/(tag+'.log'))
        try:
            render(preferred())
        except RuntimeError:
            if preferred()!='HIP':
                raise
            with on('CPU'):
                render('CPU')
    rec=read(root/name)
    before=read(root/'fixtures.json')
    if (rec['spec']!=digest(doc) or rec['matrix']!=before['state']['matrix']
         or rec['lens']!=before['state']['lens'] or before['source']!=digest(root/'camera.blend')
         or list(rec['channels'])!=['Combined',*labels]
         or any(digest(root/(k+'.exr'))!=v for k,v in rec['channels'].items())):
        raise ValueError('Changed capture or response field')
    z=il.accounting(il.pixels(root/'Combined.exr'),(il.pixels(root/(k+'.exr')) for k in labels),
           tolerance=OPT['sum_tolerance'])
    result=dict(shot=digest(root/name),model=digest(root/'fixtures.json'),setup=digest(doc),
           folder=root.relative_to(ROOT),accounting=z,variable=variable(labels),device=rec['device'])
    write(PAGE/('replay.json' if repeat else 'pilot.json'),result)
    print('Energy accounting',rec['device'],len(result['variable']),z['relative_mae'],flush=True)
    return root,request,result


if __name__=='__main__':
    basis()
    basis(True)
