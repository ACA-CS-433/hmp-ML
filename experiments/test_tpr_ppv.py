import numpy as np
import xarray as xr
import pytest
from tpr_ppv import tpr_ppv

VRAIS = [[3, 1, -2, 0, 4, -3, 2, -1, 0, 1],
         [-2, 4, 1, -3, 0, 2, -4, 1, 3, -1],
         [1, -3, 4, 2, -1, 0, 3, -2, -4, 2]]
DOUBLON = [3.5, 1, -2, 0, 4, -3, 2, -1, 0, 1]
FANTOME = [0, 0, 0, 0, 0, 0, 0, 0, 0, 10]


def X(a):
    return xr.DataArray(np.array(a, float), dims=("event", "channel"))


def test_parfait():
    assert tpr_ppv(X(VRAIS), X(VRAIS)) == (1.0, 1.0, 0, 0)


def test_un_evenement_rate():
    tpr, ppv, dou, fan = tpr_ppv(X(VRAIS), X([VRAIS[0], VRAIS[2]]))
    assert tpr == pytest.approx(2 / 3) and ppv == 1.0 and (dou, fan) == (0, 0)


def test_un_doublon():
    assert tpr_ppv(X(VRAIS), X(VRAIS + [DOUBLON])) == (1.0, 0.75, 1, 0)


def test_un_fantome():
    assert tpr_ppv(X(VRAIS), X(VRAIS + [FANTOME])) == (1.0, 0.75, 0, 1)


def test_doublon_et_fantome():
    assert tpr_ppv(X(VRAIS), X(VRAIS + [DOUBLON, FANTOME])) == (1.0, 0.6, 1, 1)


def test_aucun_evenement_estime():
    tpr, ppv, dou, fan = tpr_ppv(X(VRAIS), X(np.zeros((0, 10))))
    assert tpr == 0.0 and np.isnan(ppv)