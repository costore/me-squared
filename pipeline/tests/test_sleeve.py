import pytest
from scripts import sleeve


def spec():
    return dict(settings=[4.1]*8,states={s:dict(coordinates={'Temple':'original','Hinge':'bar','Pin':'pin','Bridge':'span'},
                terminal_fixed=True,original='original',peak_temple_mm=0.,material='Black plum lacquer',
                contacts={'Pivot sleeve':21,'Temple':37,'Eyewire':102,'Lens':0,'Inner bevel':0,'Pin':88},
                bridge={'Eyewire':60,'Lens':0,'Inner bevel':0}) for s in 'RL'})


def test_control_cannot_move_the_arms_or_lose_contact():
    old=spec()
    for v in old['states'].values():
        v['coordinates']['Temple']='free'
    control=spec()
    assert sleeve.controls(control,old)
    for name,value in [('peak_temple_mm',.01),('material','silver'),('terminal_fixed',False)]:
        trial=spec()
        trial['states']['R'][name]=value
        assert not sleeve.controls(trial,old)
    for key in ('Hinge','Bridge','Pin'):
        trial=spec()
        trial['states']['L']['coordinates'][key]='alternate'
        assert not sleeve.controls(trial,old)
    for name,num in [('Lens',3),('Pivot sleeve',0),('Temple',0)]:
        trial=spec()
        trial['states']['R']['contacts'][name]=num
        assert not sleeve.controls(trial,old)


def test_requires_both_independent_proofs_and_identical_optics():
    def row(v):
        return dict(bridge=.05,profiles=[{k:{'cost':v} for k in ('fit','held','all')}]*2)
    cases={'proof':[row(.5),row(.34)],'print':[row(.41),row(.31)]}
    assert sleeve.qualifies(cases)
    assert not sleeve.qualifies({'proof':cases['proof']})
    assert not sleeve.qualifies(dict(cases,print=cases['print'][::-1]))
    cases['print'][1]['bridge']=.12
    assert not sleeve.qualifies(cases)
