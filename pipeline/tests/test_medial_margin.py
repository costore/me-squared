"""The local reference view protects identity while checking wet tissue geometry."""
import pytest
import numpy as np
from scripts import medial_margin as m


def test_transition_has_no_steps_in_colour_and_avoids_changes_to_the_scleral_insert():
    rgba=np.tile([.181,.082,.06,1.],(336,1)).astype('f')
    out=m.tint(rgba,.38)
    assert out.dtype==rgba.dtype and np.all(np.isfinite(out))
    assert np.array_equal(out[:42],rgba[:42])
    assert np.array_equal(out[:,3],rgba[:,3])
    assert np.max(out[:,:3])<.30 and out[140:170,1].mean()>rgba[140:170,1].mean()
    assert np.array_equal(m.tint(rgba,0.),rgba)
    with pytest.raises(ValueError):
        m.tint(rgba,.91)


def test_reject_tissue_detachment_or_much_worse_photometry():
    ref=[dict(cost=.113,error=.094,seam=.047),dict(cost=.101,error=.079,seam=.034)]
    harm=[dict(cost=.135,error=.104,seam=.072),ref[1]]
    tiny=[dict(cost=.112,error=.094,seam=.049),ref[1]]
    assert m.accept(ref,tiny,.43)
    assert not m.accept(ref,harm,.42)
    assert not m.accept(ref,tiny,.95)
    assert m.choose([ref,harm,tiny],[1.,.22,.43])==2
    assert m.choose([ref,harm],[1.,.42])==0
    with pytest.raises(ValueError):
        m.choose([ref],[1.,.4])
