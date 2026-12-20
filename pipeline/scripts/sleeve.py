"""Transfer the accepted local endpiece profile alone, with temple coordinates locked."""
from .common import CP,ROOT,read,write,digest
from . import endpiece as ep
OPT=read(ROOT/'configs/sleeve.json')


def controls(current,stock,opt=OPT):
    if current['settings']!=stock['settings'] or set(current['states'])!={'R','L'}:
        return False
    for k,new in current['states'].items():
        expected=stock['states'][k]
        if (not ep.connected(new['contacts']) or new['material']!=opt['material']
             or not new['terminal_fixed'] or new['peak_temple_mm']!=0.
             or new['original']!=new['coordinates']['Temple'] or new['bridge']!=expected['bridge']
             or any(new['coordinates'][n]!=expected['coordinates'][n] for n in ('Pin','Hinge','Bridge'))):
            return False
    return True


def qualifies(pairs):
    return set(pairs)=={'proof','print'} and all(ep.test_frames(rows) for rows in pairs.values())

def study(parent,lab,view,run=True,opt=OPT):
    from .arm_profile import initial
    from .optical_series import check
    from .runtime import blender
    from .production_batches import on
    from .waterline import border
    from .pigment_delta import resized
    if view['row']['sha256']!=ep.OPT['source']:
        raise ep.NotApplicable('No endpiece observation')
    reference=parent.parent/opt['source']/'bench/decision.json'
    if not reference.exists() or read(reference)['source']!=digest(parent/'portrait.blend'):
        raise ep.NotApplicable('No calibrated bracket on the current scene')
    base=initial(parent)
    cases=[dict(params=[]),base['from_stock']]
    native=list(view['rgb'].shape[1::-1])
    source=parent/'portrait.blend'
    pairs={}
    state=None
    camera=None
    for name,(edge,samples,seed) in opt['exposures'].items():
        directory=lab/name
        size=[round(edge*v/max(native)) for v in native]
        endpoints=resized(ep.OPT['exposure_rect'],native,size)
        job=dict(model=digest(source),trials=cases,stock=base['geometry'],evidence=base['provenance'],
             original=native,resolution=size,samples=samples,seed=seed,
             worker=digest(ROOT/'scripts/probe_sleeve.py'),box=endpoints,border=border(endpoints,size))
        plan=directory/'plan.json'
        if run and not plan.exists():
            write(plan,job)
        if read(plan)!=job:
            raise ValueError('Mismatched endpiece control')
        if run and not (directory/'series.json').exists():
            with on('CPU'):
                blender('Original temple '+name,'probe_sleeve','study',directory,
                        file=source,log=directory/'cycles.log')
        rendered=read(directory/'series.json')
        if not check(directory,rendered):
            raise ValueError('Changed backend')
        first,last=rendered
        shot=(first['position'],first['lens'])
        proposed=last['geometry']
        if (first['geometry']!={'settings':[],'states':{}} or not controls(proposed,base['geometry'],opt)
            or first['device']!='CPU' or (state is not None and (state!=proposed or camera!=shot))):
            raise ValueError('Inconsistent connection at final exposure')
        camera=shot
        state=proposed
        pairs[name]=[ep.readouts(view,directory/f'{i:03d}.png') for i in range(2)]
    info=dict(source=digest(source),stock=base['geometry'],provenance=base['provenance'],
              geometry=state,pairs=pairs,control=cases[1],qualified=qualifies(pairs),
              images={name:digest(lab/name/'series.json') for name in pairs})
    doc=lab/'decision.json'
    if run and not doc.exists():
        write(doc,info)
    if read(doc)!=info:
        raise ValueError('Changed locked-rod measurement')
    return info


def update(path):
    data=read(path)
    return dict(edit=dict(control=data['control'],decision=digest(path)),closure=data['provenance'],
        qualified=data['qualified'],method='Locked temple rods, reconstructed endpieces and bridge termination only.')


def proposal(parent,folder,cfg,view):
    """Check the independently measured bracket ends on unchanged temple rods. Require two new capture pairs and verify both complete metal arms are unchanged."""
    dst=folder/'bench'
    doc=dst/'decision.json'
    study(parent,dst,view,not doc.exists())
    data=update(doc)
    cfg['native']=dict(sleeve=data['edit'])
    return data


def audit(parent,folder):
    from .analyze_photos import selected
    info=study(parent,folder/'bench',selected()[0],False)
    data=update(folder/'bench/decision.json')
    if (info['geometry']!=read(folder/'prepared.json')['statistics']
        or data!=read(folder/'changes.json')['updates'] or data['edit']!=read(folder/'params.json')['native']['sleeve']):
        raise ValueError('Unverified arm')
    checks=read(folder/'post/scores.json')['runs']
    if any(checks[k.name]['image_sha256']!=digest(k/'matched.png') for k in (parent,folder)):
        raise ValueError('Changed portrait images')
    for name in ['delta.npy','bindings.npz','optics.npz','albedo.png','pores.png','roughness.png',
                 'subsurface.png','specular.png','illumination_mask.png']:
        if digest(folder/name)!=digest(parent/name):
            raise ValueError('Unexpected facial change')
    if any('min_gap_mm' not in q for q in read(folder/'hardware/distances.json')['surfaces'].values()):
        raise ValueError('Missing assembly inspection')
    return dict(stock=info['provenance'],qualified=info['qualified'],assembly=ep.mechanical(folder)[1])


def stage():
    from .native_selection import build
    return build('arm_profile','sleeve',237,'caps',
        'arm_profile endpiece probe_endpiece probe_relay optical_series postauricular probe_mount mount assembly '
        'appearance_metrics complexion pigment_delta wire_finish anchor surface_contact ear_hook',
        ['sleeve','arm-profile','arm-satin','endpiece','wire-finish','mount','anchor','ear-hook'],ep.criterion,audit)


def main():
    from .native_pass import perform
    return perform('arm_profile','sleeve','p237_caps',proposal,ep.criterion,
                   'front face left45 right45 left90 right90 eye',ep.NotApplicable)


if __name__=='__main__':
    main()
