"""One fixed control must agree over both the selected and alternate beard treatment."""
import pytest
from scripts import canthal_transfer as t,fornix as f


def test_replication_is_fixed_without_refitting_or_reusing_the_noise_pattern():
    opt=t.options()
    assert len(opt['trials'])==2 and opt['trials'][0]==f.OPT['trials'][0]
    assert opt['trials'][1]==f.OPT['trials'][5] and opt['fixed']
    for k in ['screen','verification','large','eye','detail']:
        assert opt[k]['seed'] not in [f.OPT[v]['seed'] for v in ['screen','verification','large','eye','detail']]
        assert opt[k]['samples']>=f.OPT[k]['samples']
    assert opt['gate']==f.OPT['gate'] and opt['protect']==f.OPT['protect']


def test_the_calibration_does_not_change_with_the_paired_parent():
    trials=[dict(params=[0,0,0,0,0,0,0],ratio=1.),
            dict(params=f.OPT['trials'][5],ratio=.415)]
    assert t.locked(trials)
    assert not t.locked(trials[:1])
    assert not t.locked(trials+trials[1:])
    assert not t.locked([trials[0],dict(trials[1],params=f.OPT['trials'][1])])
