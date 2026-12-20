"""A spatially different, reflection-paired check of the same photographed face."""
import numpy as np
import pytest
from scripts import crop_repeat as c


def test_recheck_uses_a_distinct_deterministic_set_of_offsets():
    original=np.array(c.stability.OPT['probes'])
    probe=c.design()
    x=np.array(probe['probes'])
    assert x.shape==(64,4) and not set(map(tuple,x))&set(map(tuple,original))
    assert np.allclose((x[0::2]+x[1::2])*.5,[1.,0.,0.,0.])
    assert c.design()==probe and np.all(abs(x-[1,0,0,0])<=[.04,1.1,.0123,.0094])


def test_matching_rejects_one_sided_offsets_and_tracks_wins_without_relabeling():
    def make(missing,identity,lm):
        return dict(observed=[dict(index=k,sface=identity,landmarks=lm) for k in range(64) if k!=missing])
    names={'base':make(5,.87,2.8),'other':make(13,.86,2.7)}
    a=c.paired(names,names,'base')
    assert a['common']==60
    assert not set(a['indices'])&{4,5,12,13}
    s=a['native']['other']
    assert s['identity']['wins']==0 and s['landmark']['wins']==60
    assert s['landmark']['delta']==pytest.approx(-.1)
    names['other']['observed'].append(names['other']['observed'][0])
    with pytest.raises(ValueError):
        c.paired(names,names,'base')
