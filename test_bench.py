import numpy as np
import pytest
from bench import adi_cv2, segment, croston, sba, tsb, metrics


def test_segmentation():
    y = np.array([0, 0, 4, 0, 0, 4], dtype=float)   # 1 vente tous les 3 jours
    adi, cv2 = adi_cv2(y)
    assert adi == 3 and cv2 == 0                    # quantités toujours égales
    assert segment(adi, cv2) == "intermittent"


def test_croston_sba_tsb():
    y = np.array([0, 2] * 50, dtype=float)          # 2 unités, 1 jour sur 2
    assert croston(y)[0] == pytest.approx(1.0)      # 2 / 2 = 1 par jour
    assert sba(y)[0] == pytest.approx(0.95)         # 1 x (1 - 0,1 / 2)
    stopped = np.append(y, np.zeros(60))            # le produit ne se vend plus
    assert croston(stopped)[0] == pytest.approx(1.0)  # Croston ne le voit pas
    assert tsb(stopped)[0] < 0.01                     # TSB descend vers 0


def test_metrics():
    train = np.array([0] * 7 + [2] * 7, dtype=float)  # erreur naïve = 2
    test, pred = np.zeros(28), np.ones(28)            # on prévoit 1 de trop
    assert metrics(train, test, pred) == (1.0, 0.5, 1.0)
