"""GPU micro-batch vs JSON effective batch for GWN on an 8 GiB card."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.cuda_device import stgnn_accum_plan, suggest_stgnn_micro_batch

EIGHT_GB = 8 * 1024 ** 3


def test_w21_keeps_json_batch_on_8gb():
    micro, accum, effective = stgnn_accum_plan(128, 21, 36, total_memory=EIGHT_GB)
    assert effective == 128
    assert micro == 128
    assert accum == 1


def test_w300_uses_micro_batch_and_accumulates_to_128():
    micro, accum, effective = stgnn_accum_plan(128, 300, 36, total_memory=EIGHT_GB)
    assert effective == 128
    assert 1 <= micro <= 16
    assert micro < 128
    assert accum == (128 + micro - 1) // micro
    assert accum * micro >= 128


def test_halving_never_exceeds_cap():
    cap = suggest_stgnn_micro_batch(256, 300, 36, total_memory=EIGHT_GB)
    assert cap <= 16
    assert (cap & (cap - 1)) == 0 or cap == 1
