from scripts import alloy_response as a


def test_gloss_trials_cover_both_axes_and_permit_light_metal():
    x=a.OPT['steps']
    assert x[0]==a.original.OPT['steps'][0]
    assert {0.,.25}=={s[6] for s in x}
    assert all(s[1]>1. for s in x[1:])
    assert all(0.<.23*s[1]<.48 and .23<=.418*s[3]<.59 for s in x)
    assert len(set(tuple(s) for s in x))==len(x)


def test_do_not_stack_on_top_of_another_finish():
    assert a.eligible({'initial':'a','best':'a'})
    assert not a.eligible({'initial':'a','best':'b'})
