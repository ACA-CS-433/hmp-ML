import numpy as np
import pytest
import xarray as xr

from tpr_ppv import tpr_ppv

TRUE = [[3, 1, -2, 0, 4, -3, 2, -1, 0, 1],
        [-2, 4, 1, -3, 0, 2, -4, 1, 3, -1],
        [1, -3, 4, 2, -1, 0, 3, -2, -4, 2]]
DUPLICATE = [3.5, 1, -2, 0, 4, -3, 2, -1, 0, 1]  # close to true event 1
GHOST = [0, 0, 0, 0, 0, 0, 0, 0, 0, 10]          # closer to the null event than to any true event


def topo(events):
    return xr.DataArray(np.array(events, float), dims=("event", "channel"))


def test_perfect_recovery():
    assert tpr_ppv(topo(TRUE), topo(TRUE)) == (1.0, 1.0, 0, 0)


def test_one_missed_event():
    tpr, ppv, n_dup, n_ghost = tpr_ppv(topo(TRUE), topo([TRUE[0], TRUE[2]]))
    assert tpr == pytest.approx(2 / 3) and ppv == 1.0 and (n_dup, n_ghost) == (0, 0)


def test_one_duplicate():
    assert tpr_ppv(topo(TRUE), topo(TRUE + [DUPLICATE])) == (1.0, 0.75, 1, 0)


def test_one_ghost():
    assert tpr_ppv(topo(TRUE), topo(TRUE + [GHOST])) == (1.0, 0.75, 0, 1)


def test_duplicate_and_ghost():
    assert tpr_ppv(topo(TRUE), topo(TRUE + [DUPLICATE, GHOST])) == (1.0, 0.6, 1, 1)


def test_no_estimated_event():
    tpr, ppv, n_dup, n_ghost = tpr_ppv(topo(TRUE), topo(np.zeros((0, 10))))
    assert tpr == 0.0 and np.isnan(ppv)

def test_ghosts_given_by_external_criterion():
    # the flagged event is the ghost: same result as the default criterion
    ghosts = [False, False, False, True]
    assert tpr_ppv(topo(TRUE), topo(TRUE + [GHOST]), ghosts=ghosts) == (1.0, 0.75, 0, 1)


def test_ghosts_flag_overrides_null_criterion():
    # an external criterion can flag a duplicate as a ghost
    ghosts = [False, False, False, True]
    assert tpr_ppv(topo(TRUE), topo(TRUE + [DUPLICATE]), ghosts=ghosts) == (1.0, 0.75, 0, 1)


def test_ghosts_all_false_keeps_duplicates():
    ghosts = [False, False, False, False]
    assert tpr_ppv(topo(TRUE), topo(TRUE + [DUPLICATE]), ghosts=ghosts) == (1.0, 0.75, 1, 0)


def test_ghosts_wrong_length():
    with pytest.raises(ValueError):
        tpr_ppv(topo(TRUE), topo(TRUE + [GHOST]), ghosts=[False, True])