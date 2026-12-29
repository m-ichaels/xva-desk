import numpy as np
import pytest

from xva.curves import ZeroCurve
from xva.hw import HullWhite
from xva.model import CrossCurrencyModel

try:  # one logical CPU, as for every run in this repo
    import psutil

    psutil.Process().cpu_affinity([2])
except Exception:
    pass


@pytest.fixture(scope="session")
def usd_curve():
    t = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10, 20, 30.0])
    return ZeroCurve(t, 0.043 + 0.004 * (1 - np.exp(-t / 3.0)), "USD test")


@pytest.fixture(scope="session")
def gbp_curve():
    t = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10, 20, 25.0])
    return ZeroCurve(t, 0.040 + 0.006 * (1 - np.exp(-t / 5.0)) - 0.002 * np.exp(-t), "GBP test")


@pytest.fixture(scope="session")
def model(usd_curve, gbp_curve):
    corr = np.array([[1.0, 0.6, -0.35], [0.6, 1.0, -0.15], [-0.35, -0.15, 1.0]])
    return CrossCurrencyModel(HullWhite(0.03, 0.009, usd_curve), HullWhite(0.08, 0.011, gbp_curve), 1.27, 0.08, corr)
