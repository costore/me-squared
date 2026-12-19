import numpy as np
from scripts.surface_atlas import chart, spread


def test_cropped_chart_retains_loop_order_at_two_separate_islands():
    p=np.array([[0.,0.,0.],[3.,0.,0.],[3.,3.,0.],[0.,3.,0.],[6.,0.,0.],[6.,3.,0.]])
    q=np.array([[0,1,2,3],[1,4,5,2]])
    uv=np.array([[[1,2],[4,2],[4,5],[1,5]],[[6,2],[9,2],[9,5],[6,5]]],float)/10
    rows,cols,positions=chart(p,q,uv,np.ones(len(p)),10)
    assert len(rows)==18 and (positions[:,2]==0.).all()
    assert np.allclose(positions[(rows==6)&(cols==6)],[3.5,1.5,0.])
    r,c,x=chart(p,q,uv,np.array([0,0,0,0,1,1]),10)
    assert len(x)==9 and c.min()==6


def test_padding_changes_only_the_updated_island_and_its_own_gutter():
    valid=np.zeros((20,20),bool)
    valid[2:17,2:7]=1
    valid[2:17,10:17]=1
    change=np.zeros_like(valid)
    change[7:15,10:14]=1
    dst,src=spread(valid,change,4)
    d=np.unravel_index(dst,valid.shape)
    s=np.unravel_index(src,valid.shape)
    assert len(dst)>2 and np.all(d[1]>=9)
    assert change[s].all() and not valid[d].any()
