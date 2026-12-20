from scripts import radiance_layers as a
import numpy as np
import pytest


def test_air_and_lights_have_distinct_immutable_reflections():
    lamps=[dict(position=[1,3,4],energy=3.),dict(position=None,energy=.2)]
    keys=a.register(lamps)
    assert list(keys.values())==['Recovered • 00','WORLD',None]
    assert a.variable(keys)==['Key00']
    with pytest.raises(ValueError):
        a.register([lamps[0]])
    with pytest.raises(ValueError):
        a.register([lamps[1]])
    with pytest.raises(ValueError):
        a.variable(dict(Fixed=None,Key00='Eyelight • 00'))


def test_photo_sensor_response_identical():
    f=np.arange(30.).reshape(10,3)/19.
    state=dict(exposure=.32,gamma=.743,look='None',transform='Standard')
    y=a.display(f,state)
    assert np.all(y>=0.) and np.all(y<=1.)
    assert np.max(abs(a.scene_linear(y,state)[y<.999]-f[y<.999]))<2.e-6
    with pytest.raises(ValueError):
        a.display(f,dict(state,transform='AgX'))
