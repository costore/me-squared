import numpy as np


def test_continue_colour_through_a_mask_without_printing_frame_or_losing_freckles():
    from scripts.dermal_solver import continuation
    h,w=180,241
    y,x=np.mgrid[:h,:w]
    broad=.31*np.sin(x/85.)+.17*y/h
    mark=(x-171)**2+(y-45)**2<9
    signal=broad-.23*mark
    gap=(abs(x-98+.06*y)<15)
    corrupt=signal-.64*gap
    valid=(~gap).astype('f')
    fixed=continuation(corrupt.astype('f'),valid,1.)
    assert abs(fixed[gap]-broad[gap]).mean()<.026
    assert (fixed[mark]-broad[mark]).mean()<-.12
    assert np.isfinite(fixed).all()


def test_remove_illumination_without_reversing_tint_or_clipping_healthy_ranges():
    from scripts.dermal_solver import reduce_exposure
    raw=np.array([[-.55,-.7,-.67],[.46,.59,.61],[.008,.008,.008]])
    out=reduce_exposure(raw,np.array([.48,.49,1.]),.8,.61)
    assert np.max(abs(out))<.34
    assert out[0,0]>out[0,1] and out[1,2]>out[1,0]
    assert out[2,0]>.007


def test_subdivision_border_pixels_are_not_sent_to_adjacent_texel():
    from scripts.dermal_solver import shared_indices
    valid=np.array([[False,True,True,False],[True,False,True,True]])
    within,number=shared_indices(valid,np.array([1,2,3,4,5,6]))
    assert within.tolist()==[True,True,False,True,False,True]
    assert number.tolist()==[0,1,2,3]
