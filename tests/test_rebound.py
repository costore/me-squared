import copy
import pytest
from scripts import rebound as rb


def records():
    lamps={'Bounce':[[.3,-.42,.13],.64,2.,[.84,.91,1.]],'Softbox':[[.1,-.42,.13],.64,2.,[1.,1.,1.]]}
    return [dict(name='metered_%02d'%j,exposure=.02,lights=lamps,
            eyelight=dict(location=[0.,-.735,.153],power=1.09,size=[.066,.107],color=[.98,.995,1.]))
            for j in range(1,7)]


def test_companion_panel_preserves_primary_and_never_changes_reference_rig():
    rows=records()
    initial=copy.deepcopy(rows)
    def candidate(x):
        return dict(location=[x,-.735,-.339],size=[.085,.064])
    result=rb.trials(rows,[candidate(-.274),candidate(.184),candidate(-.3)])
    assert rows==initial and len(result)>2
    assert len({r['name'] for r in result})==len(result)
    for profile in result:
        lamp=profile['companion']
        assert lamp['location'][-1]<-.24 and lamp['power']>0.
        assert profile['eyelight']['location'][2]>.10 and profile['eyelight']['power']>0.
        assert profile['transport']['clamp']>5 and profile['transport']['glossy']<=1.
        assert lamp['power']+profile['eyelight']['power']<2.5
        assert profile['lights']['Bounce'][2]<=2.
    assert rb.trials(rows,[])==[]


def test_lower_screen_excludes_bright_reflections_and_locations_behind_the_face():
    rb.verify(dict(clamp=32.,glossy=.25))
    for cfg in [dict(clamp=0.,glossy=.5),dict(clamp=111.,glossy=.3),dict(clamp=20.,glossy=-.001)]:
        with pytest.raises(ValueError):
            rb.verify(cfg)
    assert rb.valid(dict(location=[.12,-.735,-.342],size=[.083,.05]),1.05)
    assert not rb.valid(dict(location=[.12,.535,-.342],size=[.083,.05]),1.)
    assert not rb.valid(dict(location=[.12,-.735,-.342],size=[.003,.004]),1.)


def test_production_light_search_includes_a_lower_panel_for_valid_ray_bundle(tmp_path,monkeypatch):
    import numpy as np
    from scripts import delivery,studio_reflex,portrait_meter
    panels=[dict(location=[-.274,-.735,-.339],size=[.085,.064])]
    def trace(src,folder,options):
        folder.mkdir()
        np.save(folder/'paths.npy',np.ones((103,11)))
        return []
    monkeypatch.setattr(studio_reflex,'trace',trace)
    monkeypatch.setattr(studio_reflex,'trials',lambda a,b:[])
    monkeypatch.setattr(rb,'positions',lambda data:panels)
    monkeypatch.setattr(portrait_meter,'profiles',lambda *a:records())
    config=dict(options=[dict(name='studio')],reverse_trace=True)
    result=delivery.studio_profiles(tmp_path/'base.blend',tmp_path,config,True)
    assert any('companion' in item for item in result['options'])
    assert len(config['options'])==1


def test_elliptic_companion_has_a_measured_studio_profile_and_bounded_radiance():
    from scripts import portrait_meter as m
    looks={m.OPT['looks'][r['look']] for r in m.SOLVE['views']}
    assert {'AgX - Punchy','AgX - Very High Contrast'}<=looks
    rows=records()+[dict(records()[0],name='metered_%02d'%i) for i in range(7,11)]
    panels=[dict(location=[-.22+i*.072,-.735,-.37],size=[.088,.065]) for i in range(9)]
    selected=[r for r in rb.trials(rows,panels) if r['companion'].get('shape')=='ELLIPSE']
    assert len(selected)>=3
    for row in selected:
        panel=row['companion']
        a,b=panel['size']
        assert panel['power']/(.785398*a*b)<=425.
        assert not row['eyelight'].get('shape') or row['eyelight']['shape']=='ELLIPSE'


def test_irregular_lamp_footprint_is_rejected():
    assert not rb.valid(dict(location=[.19,-.735,-.299],size=[.09,.07],shape='TRIANGLE'),1.)
    assert not rb.valid(dict(location=[.19,-.735,-.299],size=[.06,.048],shape='ELLIPSE'),1.09)
