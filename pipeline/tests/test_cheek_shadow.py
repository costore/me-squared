import pytest
import numpy as np
from scripts import cheek_shadow as c


def test_pairwise_strip_contrast_cancels_broad_slope_and_reports_shadow_fraction():
    y,x=np.mgrid[:240,:360]
    r=140.+.12*x-.16*y
    shade=14.*np.exp(-(y-100.)**2/(2.*4.**2))
    line=dict(start=[40,100],end=[305,100],width=4,offset=28)
    a=c.strip(r-shade,line)
    b=c.strip(r,line)
    assert a['contrast']>9. and abs(b['contrast'])<.001
    v=c.explained(a,b,c.strip(r+1,line))
    assert v['fraction']>.995 and v['consistent']
    assert not c.explained(a,a,b)['consistent']
    with pytest.raises(ValueError):
        c.strip(r,dict(line,start=[0,3]))
    with pytest.raises(ValueError):
        c.strip(r,dict(line,start=line['end']))


def test_flat_reference_does_not_give_a_false_shadow_measurement():
    a=dict(contrast=.02)
    assert c.explained(a,a,a)['fraction'] is None
    assert not c.explained(a,a,a)['consistent']
