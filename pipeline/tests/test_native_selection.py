import pytest
from scripts import native_selection as gate


def test_needs_a_repeatable_image_and_provenance_for_each_change():
    proof=dict(initial='src',best='rev',skipped=[],local_gate=True)
    step=dict(parent='src',accepted=True,local_improved=True,result=dict(loss=.17))
    gate.confirm(proof,step,'rev',True,True,.17)
    for key,v in [('initial','other'),('best','src'),('skipped',['unconfirmed']),('local_gate',False)]:
        with pytest.raises(ValueError):
            gate.confirm(dict(proof,**{key:v}),step,'rev',True,True,.17)
    for changes in [dict(parent='wrong'),dict(accepted=False),dict(result=dict(loss=.171))]:
        with pytest.raises(ValueError):
            gate.confirm(proof,dict(step,**changes),'rev',True,True,.17)
    for gates in [(True,False),(False,True),(False,False)]:
        with pytest.raises(ValueError):
            gate.confirm(proof,step,'rev',*gates,.17)


def test_local_failure_keeps_parent_even_when_overall_improves():
    gate.confirm(dict(initial='prior',best='prior',skipped=[],local_gate=True),
                 dict(parent='prior',accepted=False,local_improved=False,result=dict(loss=.13)),
                 'edit',False,True,.13)


def test_chin_stage_hashes_the_bake_and_signed_probe_implementation():
    from scripts.chin_variant import stage
    s=stage()
    assert s.label=='chin_variant' and all(p.is_file() for p in s.files)
    assert {'mentum.json','mentum.py','probe_head.py','probe_mentum.py','registered_variant.py',
            'probe_chin_variant.py','anchor.py','native_selection.py'}<={p.name for p in s.files}


def test_root_stage_registers_all_screening_and_relight_dependencies():
    from scripts.root_pigment import stage
    s=stage()
    assert s.label=='root_pigment' and all(p.is_file() for p in s.files)
    assert {'sub-labial.json','root-band.json','studio.json','root-pigment.json','probe_root_pigment.py',
            'root_band.py','probe_tone_studio.py','studio.py','native_selection.py'}<={p.name for p in s.files}
