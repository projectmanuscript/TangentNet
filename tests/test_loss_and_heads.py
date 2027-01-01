"""Loss step weights, orientation positive weight, the two-peak head check and ICC."""

import numpy as np
import torch

from tangentnet.losses import orientation_loss_multi, step_weights
from tangentnet.metrics import two_peaks
from tangentnet.stats import icc_2_1


def test_step_weights_sum_to_one():
    assert step_weights(2) == [0.25, 0.25, 0.5]
    assert step_weights(0) == [1.0]
    assert abs(sum(step_weights(1)) - 1) < 1e-9


def test_orientation_pos_weight_default_one():
    o = torch.zeros(1, 12, 4, 4)
    t = torch.ones(1, 12, 4, 4)
    w = torch.ones(1, 1, 4, 4)
    assert torch.isclose(orientation_loss_multi(o, t, w), orientation_loss_multi(o, t, w, 1.0))
    assert orientation_loss_multi(o, t, w, 2.0) > orientation_loss_multi(o, t, w)


def test_two_peaks_needs_30_degrees():
    o = np.zeros((12, 4))
    o[[0, 1], 0] = 0.9  # neighbours: one broad peak
    o[[0, 6], 1] = 0.9  # 90 deg apart
    o[[0, 11], 2] = 0.9  # neighbours across the 180-degree wrap
    o[[0, 2], 3] = 0.9  # exactly 30 deg
    assert two_peaks(o).tolist() == [False, True, False, True]


def test_icc():
    x = np.array([9, 6, 8, 7, 10, 6.0])
    assert icc_2_1(x, x) == 1.0
    assert icc_2_1(x, x + 1) < 1.0
    assert icc_2_1(x, x[::-1]) < 0.5
