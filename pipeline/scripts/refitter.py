"""Refit the incident light field after changing the physical lens-to-cornea distance."""
import numpy as np
from .common import ROOT,read,write
from .penumbra import capture,evaluate_lamps
from .feedback import WORK


def directions(results,settings):
    options=list(settings['angles'])
    for row in sorted(results,key=lambda r:r['rmse_mm'])[:settings['n_sources']]:
        for dx,dy,width in settings['offsets']:
            options.append([float(row['azimuth']+dx),min(88.,float(row['elevation']+dy)),width])
    return options


def selected(lights,min_width,depth):
    return np.array([lamp['position'] is None or lamp['diameter']>=min_width or
                -lamp['position'][1]>=depth for lamp in lights])


def specification(parent):
    spec=read(ROOT/'configs/window.json')
    base=read(ROOT/'configs/penumbra.json')
    path=WORK/'p36_vertex/changes.json'
    prior=read(path)['updates'].get('parallax',[]) if path.is_file() else []
    spec['angles']=directions(prior,spec)
    return {**base,**spec}


def proposal(parent,folder,cfg,view):
    """Change the real recovered lamp sizes. Constrain grazing lights with the observed bridge and lower rim shadow displacement."""
    settings=specification(parent)
    root,layout,prior=capture(parent,folder,settings)
    use=selected(layout,settings['min_width'],settings['grazing_depth'])
    settings.update(allowed=use.tolist())
    lamps,results=evaluate_lamps(root,layout,prior,cfg,view,settings)
    write(folder/'fit.json',results)
    cfg['camera']['gamma']=results['best']['gamma']
    cfg['light']['calibrated']=lamps
    cfg['quality']=settings['samples']
    return dict(held_out=results['best'],baseline=results['baseline'],lights=lamps,visible=use,
                 measured_candidates=len(layout)+1)


def criterion(parent,folder,before,after):
    stats=read(folder/'fit.json')
    a,b=stats['baseline'],stats['best']
    def local(metric):
        return sum(metric['regions'][k]['delta_e76']*w for k,w in
             [('nose',.44),('periocular',.26),('lips',.12),('glasses',.081),('eyes',.099)])
    old,new=local(before),local(after)
    return (b['error']<=a['error']*1.005 or new<old),dict(held_out=[a['error'],b['error']],local=[old,new])
