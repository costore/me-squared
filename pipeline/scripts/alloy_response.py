"""Independent sweep of a lighter alloy with a broader specular lobe."""
from . import wire_finish as original
from .common import read,ROOT
OPT=dict(original.OPT,**read(ROOT/'configs/alloy-response.json'))
WORK=original.WORK


def eligible(previous):
    return previous['initial']==previous['best']


def pilot(src,lab,view):
    return original.pilot(src,lab,view,OPT)


def proposal(parent,folder,cfg,view):
    """Evaluate a lighter, broader metal lobe including isotropic controls. Require the same centerline, glare, color, edge, eye and overall portrait tolerances as the first alloy study."""
    from .common import digest
    if not eligible(read(WORK/'wire_finish.json')):
        raise original.Weak('The existing frame response was already adjusted')
    if not cfg.get('glasses',{}).get('precision') or not cfg.get('optical_scene',{}).get('bevel'):
        raise original.Weak('No registered metal surfaces')
    proof=original.study(parent,folder,view,OPT)
    cfg['native']=dict(alloy_response={key:proof[key] for key in ('trial','expected')})
    cfg['quality']=read(parent/'params.json')['quality']
    return dict(choice=proof['index'],solution=digest(folder/'proof'/parent.name/'solution.json'),
               provenance='Estimated metal color and polish from the near-frontal view.')


def main():
    from .native_pass import perform
    return perform('relief_guard','alloy_response','p215_alloy',proposal,original.criterion,
                   'front face right45 left45 eye right90 left90',original.Weak)


if __name__=='__main__':
    main()
