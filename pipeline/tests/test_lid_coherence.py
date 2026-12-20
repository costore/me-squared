"""The upper-lid pass is limited before projection and must reject overpowered relighting."""
import numpy as np
import pytest
from scripts import lid_coherence as m


def test_bounded_fields_do_not_trace_jpeg_edges_in_highlights():
    y,x=np.indices((72,142))
    signal=.10*np.sin(x*1.1)+.035
    ctx=dict(area=np.ones(x.shape,'f'),px=1.,goal=np.log(np.where(x>71,.91,.5)))
    bounded=m.tone(ctx,signal,[.79,.064,.88])
    assert np.max(abs(bounded))<=.064001
    assert np.std(bounded[:,90:])<.44*np.std(bounded[:,:54])
    assert abs(bounded[:,:55].mean())<.004
    assert m.OPT['relight']==m.film.OPT['relight']
    assert m.OPT['gate']==m.film.OPT['gate']
    with pytest.raises(ValueError):
        m.tone(ctx,signal,[1.,.11,.80])


def test_traces_can_be_reused_but_previous_outputs_are_never_written(tmp_path):
    source=tmp_path/'earlier'
    trial=tmp_path/'current'
    for name in ['rays/x/bare.exr','calibration/derivative.npz','calibration/paired/000.png',
                 'calibration/test_01/albedo.png','calibration/paired/cycles.log']:
        p=source/name
        p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text('original')
    m.reuse(source,trial)
    changed=trial/'calibration/derivative.npz'
    assert (trial/'calibration/paired/000.png').is_file()
    assert not (trial/'calibration/test_01/albedo.png').exists()
    assert not (trial/'calibration/paired/cycles.log').is_file()
    changed.write_text('changed')
    assert (source/'calibration/derivative.npz').read_text()=='original'
    with pytest.raises(ValueError):
        m.reuse(source,trial)
