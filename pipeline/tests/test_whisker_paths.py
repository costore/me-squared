import numpy as np
import pytest
from scipy.sparse import csr_matrix
from scripts import whisker_paths as p


def test_reprojected_scattering_is_conserved_for_a_fixed_and_tilted_shaft():
    h,w=14,13
    y=np.arange(2,11)
    x=np.full_like(y,6)
    xy=np.stack([x,y],1)[None].astype('d')
    q=xy.copy()
    q[0,:,0]+=np.linspace(0.,1.2,len(y))
    bright=np.zeros((h,w))
    bright[y,x]=.122
    table=csr_matrix((np.ones(len(y)),(y*w+x,np.zeros(len(y),int))),shape=(h*w,1))
    bank=p.transport(table,bright,xy,np.stack([xy,q],1))
    assert bank.shape==(2,h*w)
    a,b=bank.toarray().reshape(2,h,w)
    assert np.allclose(a,bright)
    assert np.allclose(a.sum(1),b.sum(1))
    assert np.allclose(b[2],a[2])
    assert b[10,7]>b[10,6]


def test_discrete_solver_prefers_learned_motion_with_unchanged_root():
    m=np.zeros((9,182))
    for j in range(9):
        m[j,j*20:j*20+16]=.17
    target=m[1]*.7+m[3]*.4+m[8]*.82
    weight=np.ones(182)
    indices,gains,stats=p.solve(csr_matrix(m),target,weight,[0.,.1,.2])
    assert list(indices)==[1,0,2]
    assert np.max(abs(gains-[.7,.4,.82]))<.07
    assert stats['after']<stats['before']*.09
    with pytest.raises(ValueError):
        p.solve(csr_matrix(m),target,weight,[0.,.2])


def test_held_pixel_changes_cannot_shift_a_prior():
    m=np.zeros((4,170))
    m[0,0:20]=.19
    m[1,23:49]=.18
    m[2,53:75]=.14
    m[3,90:141]=.13
    target=m[1]+m[2]
    weight=np.ones(170)
    weight[90:]=0
    a,b,_=p.solve(csr_matrix(m),target,weight,[0.,.1])
    target[90:]=.98
    x,y,_=p.solve(csr_matrix(m),target,weight,[0.,.1])
    assert np.array_equal(a,x) and np.array_equal(b,y)
