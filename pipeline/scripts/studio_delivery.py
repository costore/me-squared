"""Append the transmitted-fill experiment to the base studio, leaving reference plates independent."""
from dataclasses import replace
from .common import ROOT,read
from . import delivery as base

LIGHTING=dict(base.LIGHTING,fill_meter=bool(read(ROOT/'configs/eye-meter.json').get('anchor')))


def add_fills(source,place,config,render=False):
    if not config.get('fill_meter'):
        return config
    from .eye_meter import proposals,OPT
    parent=next((r for r in config['options'] if r['name']==OPT['anchor']),None)
    if not parent:
        return config
    extra=proposals(source,place/'eye-meter',parent,render)
    return dict(config,options=config['options']+extra)


def calibrated(source,place,render=False):
    # Base fitting verifies the original positions, measured light groups, turn,
    # scalp controls and complete schedule. The extension uses those same lights.
    measured=base.studio_profiles(source,place,LIGHTING,render)
    return add_fills(source,place,measured,render)


def expose():
    from .studio_memo import restore
    from .portraits import run
    from .macro_focus import resolve
    folder=base.current()
    place=base.STUDIO
    restore(folder,place)
    from .response_sync import make
    make(folder,place/'source',keys=('edit',))
    source=place/'source'/base.EDIT
    run(source,base=place,spec=calibrated(source,place,True))
    resolve(place,render=True)


def inspect():
    from .studio_quality import lens_measures,extra_light
    place=base.STUDIO
    source=place/'source'/base.EDIT
    from .response_sync import verified
    if not verified(read(place/'source/edit.json'),read(base.current()/'params.json')['camera']):
        raise ValueError('Studio sweep used an earlier response curve')
    config=calibrated(source,place)
    # The list is already fully calibrated. The base validator accepts a fixed
    # schedule to check all of its exposures and the subsequent adaptive steps.
    products,summary=base.inspect_lights(source,place,base.current().name,dict(config,reverse_trace=False))
    if config.get('paired_controls'):
        for entry in read(place/'selected.json')['scores']:
            folder=place/entry['name']
            doc=read(folder/'metrics.json')
            paired=doc['paired']
            glare,edges=lens_measures(folder)
            expected=extra_light(doc['identity_cosine'],paired['stable'],paired['visibility'],glare,edges)
            if (paired['edges']!=edges or paired['glare']!=glare or abs(expected-paired['delta'])>1.e-8):
                raise ValueError('Paired reflection test mismatch at '+folder.name)
    return products,summary


def stages():
    original,*other=base.stages()
    if original.label!='studio':
        raise ValueError('Studio must have a verified input before publication')
    scripts='studio_delivery eye_meter probe_eye_meter lens_edge studio_memo'
    files=[ROOT/'scripts'/(s+'.py') for s in scripts.split()]
    files+=[ROOT/'configs'/f for f in ('eye-meter.json','lens-edge.json')]
    files+=[ROOT/name for name in ('scripts/response_sync.py','scripts/probe_response_sync.py',
                                    'tests/blender_response.py')]
    return [replace(original,action=expose,validate=inspect,files=original.files+files),*other]
