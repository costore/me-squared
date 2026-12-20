import numpy as np
import pytest
from scripts import skin_transport as st


def test_paired_spectral_jacobian_recovers_linear_channels_and_independent_probe():
    rows=st.schedule()
    assert len(rows)==12
    basis=np.asarray([r['gain'] for r in rows])
    assert np.allclose(basis[0],1.)
    assert rows[-2]['reference'] and not rows[-1]['reference']
    assert np.allclose(basis[-2],basis[-1]) and basis[-1,4]<.002
    m=np.random.default_rng(15).uniform(.012,.24,(2,3,3,8))
    frame=np.einsum('xk,hwck->xhwc',basis,m)
    J,err=st.estimate(frame)
    np.testing.assert_allclose(J,m,atol=3.e-7)
    assert err.max()<1.e-6
    frame[9]+=.055
    assert err.max()<st.estimate(frame)[1].min()
    with pytest.raises(ValueError):
        st.estimate(frame[:-1])


def test_measured_albedo_removes_cast_and_coloured_illumination_without_inventing_occluded_detail():
    rng=np.random.default_rng(369)
    neutral=np.array([.32,.22,.16])
    albedo=rng.uniform(.14,.38,(16,12,3))
    irradiance=rng.uniform(.1,.78,albedo.shape)
    irradiance[:,:4]*=0.
    base=irradiance*neutral
    diffuse=irradiance*albedo
    pigment,confidence=st.recover(diffuse,base,neutral)
    np.testing.assert_allclose(pigment[:,4:],albedo[:,4:],atol=1.e-7)
    assert not np.any(confidence[:,:4]) and np.min(confidence[:,4:])>0.
    assert np.all(np.isfinite(pigment))


def test_relative_interval_uses_colour_ratio_and_shuts_off_at_transmission_edges():
    y=np.ones((17,20,3))*.45
    y[:,3:5]*=.46
    alpha=np.full(y.shape[:2],1.)
    alpha[:,9:11]=0.
    d=st.relative(y,alpha,2.4)
    assert d[:,4].max()<-.06
    np.testing.assert_allclose(d,st.relative(y*1.81,alpha,2.4),atol=1.e-6)
    y[:,9:11]=.91
    np.testing.assert_allclose(d,st.relative(y,alpha,2.4),atol=1.e-6)
    assert abs(d[:,9:11]).max()==0.


def test_support_requires_a_verified_captured_pair():
    template={'scene':'a','camera':[0.,1.],'crop':[1,2,3,4],'device':'CPU'}
    pair=[dict(template,rig=k) for k in ['capture','portrait']]
    assert st.paired(pair)
    assert not st.paired(pair[:1])
    pair[1]['device']='GPU'
    assert not st.paired(pair)
    pair[1].update(device='CPU',camera=[0.,0.])
    assert not st.paired(pair)


def test_interrupted_device_replacement_never_mixes_metadata_with_an_old_exposure(tmp_path,monkeypatch):
    path=tmp_path/'03.exr'
    temp=path.with_suffix('.partial.exr')
    path.write_bytes(b'previous GPU exposure')
    temp.write_bytes(b'CPU proof')
    cache=path.with_suffix('.json')
    st.write(cache,dict(device='GPU'))
    from pathlib import Path
    previous=Path.replace
    def interrupt(self,dest):
        if self==temp:
            raise InterruptedError()
        return previous(self,dest)
    monkeypatch.setattr(Path,'replace',interrupt)
    with pytest.raises(InterruptedError):
        st.publish(temp,path,dict(device='CPU'))
    assert not path.exists() or st.read(cache)['device']=='GPU'
    monkeypatch.setattr(Path,'replace',previous)
    st.publish(temp,path,dict(device='CPU'))
    assert st.read(cache)['device']=='CPU' and path.read_bytes()==b'CPU proof'


def test_packed_appearance_replay_does_not_depend_on_the_labial_region_name():
    from scripts.revision import edits
    assert edits({'native':{'surface_response':{}}})==['surface_response']
