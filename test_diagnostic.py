import numpy as np
import pandas as pd
import pytest
from bench import moving_average
from diagnostic import diagnose, inject, scores

TRAIN = np.array([0, 2] * 50, dtype=float)    # 2 unités, 1 jour sur 2
TEST = np.array([0, 2] * 14, dtype=float)     # même rythme : 28 unités


@pytest.mark.parametrize("fault", ["ok", "nulle", "arret", "biais"])
def test_injected_fault_is_found(fault):
    assert diagnose(*inject(fault, TRAIN, TEST)) == fault


def test_precision_recall():
    truth = pd.Series(["nulle", "nulle", "ok", "ok"])
    found = pd.Series(["nulle", "ok", "nulle", "ok"])
    row = scores(truth, found).iloc[0]        # 1 bonne alerte, 2 alertes, 2 fautes
    assert row["precision"] == 0.5 and row["rappel"] == 0.5


def test_moving_average():
    assert moving_average(TRAIN)[0] == 1.0    # 28 unités / 28 jours
