import numpy as np

from maskops import open_mask


def test_opening_removes_thin_tail_but_keeps_the_body():
    m = np.zeros((60, 80), bool)
    m[10:40, 10:50] = True                 # wall body 30x40
    m[38:41, 50:78] = True                 # 3-px-thick tail running off to the right
    out = open_mask(m, 3)
    assert out[12:38, 12:48].all()         # interior of the body untouched
    assert not out[38:41, 55:78].any()     # tail gone
    assert (out & ~m).sum() == 0           # nothing added
    assert out.sum() >= 0.9 * m[10:40, 10:50].sum()


def test_opening_with_zero_radius_or_empty_mask_is_identity():
    m = np.zeros((5, 5), bool); m[1:4, 1:4] = True
    assert (open_mask(m, 0) == m).all()
    assert open_mask(np.zeros((5, 5), bool), 2).sum() == 0
