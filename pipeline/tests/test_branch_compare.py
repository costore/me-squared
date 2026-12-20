"""A rollout in the local experiment tree must match the production shortlist order."""
from scripts import branch_compare as bc
import pytest


def test_nomination_excludes_blocked_and_repeated_ancestors(tmp_path):
    from scripts.common import write
    stages=['early','a','b','c','d','e']
    for stage,key in zip(stages,['aa','aa','bb','cc','dd','dd']):
        write(tmp_path/(stage+'.json'),dict(best=key))
    prior=dict(best='aa',initial='ee',detail={k:dict(eligible=k!='dd') for k in ['aa','bb','cc','dd','ee']})
    assert bc.slots(prior,stages,[tmp_path],4)==['aa','bb','cc','ee']
    assert bc.slots(prior,stages,[tmp_path],3)==['aa','cc','ee']
    with pytest.raises(FileNotFoundError):
        bc.slots(prior,['missing'],[tmp_path],4)


def test_fork_takes_the_earliest_record_in_priority_order(tmp_path):
    from scripts.common import write
    old=tmp_path/'base'
    new=tmp_path/'stage'
    write(old/'local.json',dict(best='b'))
    write(new/'local.json',dict(best='c'))
    prior=dict(best='a',initial='a',detail={k:dict(eligible=True) for k in 'abc'})
    assert bc.slots(prior,['local'],[new,old],3)==['a','c']
