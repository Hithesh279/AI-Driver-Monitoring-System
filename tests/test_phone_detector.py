"""
Unit tests for YOLOv8 Phone and Bottle detection module.
"""

import sys
import time
from pathlib import Path
import numpy as np

# Ensure project root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from core.phone_detector import PhoneDetector, _HoldTimer
from config import PHONE_HOLD_TIME_SEC


def test_hold_timer_grace_period():
    timer = _HoldTimer(hold_threshold_sec=0.5, grace_period_sec=0.3)
    t0 = 1000.0

    # Frame 1: detected
    timer.update(True, t0)
    assert timer.duration_sec == 0.0
    assert not timer.is_alert

    # Frame 2: detected 0.2s later
    timer.update(True, t0 + 0.2)
    assert abs(timer.duration_sec - 0.2) < 1e-4

    # Frame 3: momentary dropout 0.1s later (within 0.3s grace period)
    timer.update(False, t0 + 0.3)
    assert abs(timer.duration_sec - 0.3) < 1e-4
    assert not timer.is_alert

    # Frame 4: detected again 0.3s later (total 0.6s from start)
    timer.update(True, t0 + 0.6)
    assert abs(timer.duration_sec - 0.6) < 1e-4
    assert timer.is_alert

    # Frame 5: lost for > grace period (0.4s after last detection)
    timer.update(False, t0 + 1.1)
    assert timer.duration_sec == 0.0
    assert not timer.is_alert


def test_phone_detector_initialization_and_blank_frame():
    detector = PhoneDetector()
    assert detector.model is not None, "YOLO model should be loaded"

    blank_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    res = detector.detect(blank_frame)

    assert isinstance(res, dict)
    assert "phone_detected" in res
    assert "confidence" in res
    assert "bbox" in res
    assert "phone_duration_sec" in res
    assert "is_phone_alert" in res
    assert not res["phone_detected"]
    assert res["confidence"] == 0.0
    assert res["bbox"] is None
