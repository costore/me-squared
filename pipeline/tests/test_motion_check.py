def test_select_only_compatible_shape_estimates_under_changing_appearance():
    from scripts.motion_check import choose
    candidates={'a':dict(compatible=True,control=dict(paired=dict(error_median=.51))),
                'b':dict(compatible=False,control=dict(paired=dict(error_median=.24))),
                'c':dict(compatible=True,control=dict(paired=dict(error_median=.39)))}
    assert choose(candidates)=='c'
    assert choose({'b':candidates['b']}) is None


def test_geometry_stages_follow_physical_lighting():
    from scripts.pipeline import feedback_stages
    groups={row.label:row for row in feedback_stages()}
    assert list(groups).index('room')<list(groups).index('motion')<list(groups).index('contour_fit')
    assert {'motion_check.py','flow_worker.py','correspondence.py','correspondence.json'}<={
                 p.name for p in groups['motion'].files}
    assert {'lip_contour.py','lip-contour.json'}<={p.name for p in groups['contour_fit'].files}
    for key in ('motion','contour_fit'):
        assert all(p.is_file() for p in groups[key].files)
