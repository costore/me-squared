import numpy as np
import pytest
from scripts import power_take as p


def test_reduces_chroma_and_overload_without_darkening_forehead():
    a=dict(nose=4.1,forehead=2.,eyes=6.2,skin=3.,periocular=5.,clip_nose=.012,clip_forehead=.002,clip_skin=.003,
       held=.031,fit=.029,identity=.896,mp=1.91,loss=.103)
    b=dict(a,nose=3.98,skin=2.92,clip_nose=.007,held=.029,fit=.028)
    assert p.evaluate(a,b)['approved']
    for k,v in [('identity',.831),('mp',2.9),('forehead',2.58),('skin',3.3),('clip_forehead',.02),
                ('eyes',6.65),('clip_nose',.019),('held',.042)]:
        assert not p.evaluate(a,dict(b,**{k:v}))['approved']
    assert not p.evaluate(a,a)['approved']
    with pytest.raises(ValueError):
        p.evaluate(a,dict(b,fit=float('nan')))


def test_no_silent_change_in_fixtures():
    lamps={f'Recovered • {k:02d}':.9 for k in range(37)}
    assert p.protect(lamps,lamps)
    values=lamps.copy()
    values['Recovered • 30']=0.
    assert not p.protect(lamps,values)
    values['Eyelight • 05']=1.1
    assert not p.protect(lamps,values)

def test_fit_reached_limits_to_float_precision():
    lamp='Recovered • 06'
    low,high=[p.cp.OPT[x] for x in ('low','high')]
    for val in (np.nextafter(low,-np.inf),np.nextafter(high,np.inf)):
        assert p.protect({lamp:1.},{lamp:val})
    for val in (low-1e-9,high+1e-9,np.inf,np.nan):
        assert not p.protect({lamp:1.},{lamp:val})
