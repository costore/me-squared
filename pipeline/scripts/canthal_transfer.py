"""Replicate the accepted local eye correction on the comparison portrait with no beard changes."""
from . import fornix as f
from .common import ROOT,CP,read
SPEC=read(ROOT/'configs/canthal-transfer.json')


def options():
    controls=SPEC['controls']
    if not SPEC['fixed'] or controls not in f.OPT['trials'][1:]:
        raise ValueError('Unregistered wet layer')
    cfg=dict(f.OPT,phase=SPEC['phase'],fixed=True,trials=[f.OPT['trials'][0],controls])
    for key,shot in SPEC['exposures'].items():
        cfg[key]=dict(f.OPT[key],**shot)
    return cfg


def locked(trials):
    return bool(len(trials)==2 and [r['params'] for r in trials]==options()['trials']
              and trials[0]['ratio']==1. and 0.<trials[1]['ratio']<f.OPT['gate']['max_pinch'])


def proposal(parent,folder,cfg,view):
    """Replicate one previously measured medial fold, scleral gradient and coating. Use new random sequences at every scale without fitting new parameters on this portrait."""
    return f.proposal(parent,folder,cfg,view,'canthal_transfer',options())


def audit(parent,folder):
    return f.audit(parent,folder,'canthal_transfer',options())


def stage():
    from .native_selection import build
    return build('temple_blend','canthal_transfer',234,'canthus',
           'fornix probe_fornix medial_margin probe_medial_margin canthus_profile probe_canthus_profile '
           'canthal duct lacrimal optical_series root_pigment studio trace_reflection '
           'raster camera pigment_delta anchor',
           ['canthal-transfer','fornix','medial-margin','canthus-profile','canthal','duct','lacrimal',
            'root-pigment','studio','anchor'],f.criterion,audit)


def main():
    from .native_pass import perform
    return perform('temple_blend','canthal_transfer','p234_canthus',proposal,f.criterion,
                   'front face left45 right45 left90 right90 eye',f.m.Uncertain)


if __name__=='__main__':
    main()
