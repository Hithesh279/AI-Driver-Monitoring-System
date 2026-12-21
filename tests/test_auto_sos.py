"""
Unit tests for Automatic Unresponsive / Crash Auto-SOS Monitor
and sudden deceleration detection in GoogleMapsService.
"""

import sys
import time
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from core.advisory import ADVISORY_TABLE, get_advisory
from core.auto_sos import AutoSOSMonitor
from core.maps_service import GoogleMapsService
from core.voice import ALERT_PHRASES
from ui.overlay import draw_hud_overlay


def _dummy_landmarks():
    return [(300, 240)] * 478


def _alert_drowsy(closed=False, dur=0.0):
    return {"is_eye_closed": closed, "closure_duration_sec": dur}


def _alert_distract(pitch=0.0, roll=0.0, head_off_road=False, gaze_off_road=False):
    return {
        "pitch": pitch,
        "roll": roll,
        "head_off_road": head_off_road,
        "gaze_off_road": gaze_off_road,
    }


def _map_state(speed_kmh=0.0, decel=None):
    return {
        "speed_kmh": speed_kmh,
        "sudden_deceleration": decel or {"detected": False},
    }


def test_auto_sos_phrases_and_advisory_exist():
    for key in ["AUTO_SOS_COUNTDOWN", "AUTO_SOS_DISPATCHED", "AUTO_SOS_CANCELLED"]:
        assert key in ALERT_PHRASES
        assert len(ALERT_PHRASES[key]) > 10
    assert "AUTO_EMERGENCY_SOS" in ADVISORY_TABLE
    adv = get_advisory("AUTO_EMERGENCY_SOS", "Critical")
    assert adv["severity"] == "CRITICAL"
    assert len(adv["steps"]) >= 3


def test_prolonged_eye_closure_countdown_and_dispatch():
    mon = AutoSOSMonitor(countdown_sec=15.0, eye_closed_sec=8.0, dispatch_cooldown_sec=60.0)
    t0 = 1000.0
    lm = _dummy_landmarks()

    # Closed for 5s — still IDLE
    st = mon.update(None, lm, _alert_drowsy(True, 5.0), _alert_distract(), _map_state(), now=t0)
    assert st["state"] == AutoSOSMonitor.STATE_IDLE
    assert st["should_announce"] is False
    assert st["should_dispatch"] is False

    # Closed for 8.5s — enters COUNTDOWN and announces once
    st = mon.update(None, lm, _alert_drowsy(True, 8.5), _alert_distract(), _map_state(), now=t0 + 3.5)
    assert st["state"] == AutoSOSMonitor.STATE_COUNTDOWN
    assert st["active"] is True
    assert st["should_announce"] is True
    assert st["trigger_type"] == "PROLONGED_EYE_CLOSURE"
    assert st["remaining_sec"] == 15.0

    # 10s later — still counting down, does not re-announce
    st = mon.update(None, lm, _alert_drowsy(True, 18.5), _alert_distract(), _map_state(), now=t0 + 13.5)
    assert st["state"] == AutoSOSMonitor.STATE_COUNTDOWN
    assert st["should_announce"] is False
    assert st["should_dispatch"] is False
    assert abs(st["remaining_sec"] - 5.0) < 0.2

    # 15s elapsed — zero-touch dispatch fires once
    st = mon.update(None, lm, _alert_drowsy(True, 23.5), _alert_distract(), _map_state(), now=t0 + 18.5)
    assert st["state"] == AutoSOSMonitor.STATE_DISPATCHED
    assert st["dispatched"] is True
    assert st["should_dispatch"] is True

    # Next frame during cooldown — does not double-dispatch
    st = mon.update(None, lm, _alert_drowsy(True, 25.0), _alert_distract(), _map_state(), now=t0 + 20.0)
    assert st["should_dispatch"] is False


def test_severe_head_slump_trigger():
    mon = AutoSOSMonitor(countdown_sec=15.0, slump_sec=8.0, slump_pitch_deg=28.0, slump_roll_deg=35.0)
    t0 = 2000.0
    lm = _dummy_landmarks()

    st = mon.update(None, lm, _alert_drowsy(), _alert_distract(pitch=-35.0), _map_state(), now=t0)
    assert st["state"] == AutoSOSMonitor.STATE_IDLE

    st = mon.update(None, lm, _alert_drowsy(), _alert_distract(pitch=-35.0), _map_state(), now=t0 + 7.5)
    assert st["state"] == AutoSOSMonitor.STATE_IDLE

    st = mon.update(None, lm, _alert_drowsy(), _alert_distract(pitch=-35.0), _map_state(), now=t0 + 8.1)
    assert st["state"] == AutoSOSMonitor.STATE_COUNTDOWN
    assert st["trigger_type"] == "SEVERE_HEAD_SLUMP"


def test_face_loss_only_triggers_after_recent_motion():
    mon = AutoSOSMonitor(
        countdown_sec=15.0,
        face_loss_after_motion_sec=5.0,
        min_motion_speed_kmh=15.0,
        motion_memory_sec=15.0,
    )
    t0 = 3000.0

    # Stationary at desk with no face -> must NOT trigger Auto-SOS
    mon.update(None, None, _alert_drowsy(), _alert_distract(), _map_state(0.0), now=t0)
    st = mon.update(None, None, _alert_drowsy(), _alert_distract(), _map_state(0.0), now=t0 + 10.0)
    assert st["state"] == AutoSOSMonitor.STATE_IDLE

    # Vehicle moves at 40 km/h, then stops and driver disappears out of view
    mon.update(None, _dummy_landmarks(), _alert_drowsy(), _alert_distract(), _map_state(40.0), now=t0 + 20.0)
    mon.update(None, None, _alert_drowsy(), _alert_distract(), _map_state(0.0), now=t0 + 21.0)
    st = mon.update(None, None, _alert_drowsy(), _alert_distract(), _map_state(0.0), now=t0 + 26.5)
    assert st["state"] == AutoSOSMonitor.STATE_COUNTDOWN
    assert st["trigger_type"] == "FACE_LOSS_AFTER_MOTION"


def test_conscious_recovery_auto_cancels_countdown():
    mon = AutoSOSMonitor(countdown_sec=15.0, eye_closed_sec=8.0, conscious_recovery_sec=2.0)
    t0 = 4000.0
    lm = _dummy_landmarks()

    # Enter countdown
    st = mon.update(None, lm, _alert_drowsy(True, 9.0), _alert_distract(), _map_state(), now=t0)
    assert st["active"] is True

    # Driver opens eyes & faces forward for 1.0s — still counting down (50% recovery)
    st = mon.update(None, lm, _alert_drowsy(False, 0.0), _alert_distract(), _map_state(), now=t0 + 1.0)
    st = mon.update(None, lm, _alert_drowsy(False, 0.0), _alert_distract(), _map_state(), now=t0 + 2.0)
    assert st["active"] is True
    assert st["recovery_progress"] >= 0.45

    # Continuous 2.1s awake & forward — auto-cancels!
    st = mon.update(None, lm, _alert_drowsy(False, 0.0), _alert_distract(), _map_state(), now=t0 + 3.1)
    assert st["state"] == AutoSOSMonitor.STATE_IDLE
    assert st["auto_cancelled"] is True
    assert st["active"] is False


def test_manual_cancel_and_rearm_grace():
    mon = AutoSOSMonitor(countdown_sec=15.0, eye_closed_sec=8.0)
    t0 = 5000.0
    lm = _dummy_landmarks()

    mon.start_countdown("Test emergency", trigger_type="MANUAL_TEST", now=t0)
    assert mon.state == AutoSOSMonitor.STATE_COUNTDOWN

    res = mon.cancel(now=t0 + 2.0)
    assert res["cancelled"] is True
    assert res["state"] == AutoSOSMonitor.STATE_IDLE

    # Immediately within cancel grace — does not instantly re-trigger
    st = mon.update(None, lm, _alert_drowsy(True, 9.0), _alert_distract(), _map_state(), now=t0 + 3.0)
    assert st["state"] == AutoSOSMonitor.STATE_IDLE


def test_sudden_deceleration_and_impact_spike():
    maps = GoogleMapsService()
    maps.update_position(14.4673, 78.8242, reported_speed_kmh=55.0)
    st_stop = maps.update_position(14.4674, 78.8243, reported_speed_kmh=0.0)
    assert st_stop["sudden_deceleration"]["detected"] is True
    assert st_stop["sudden_deceleration"]["drop_kmh"] >= 50.0

    # Combine with violent frame-diff shake spike in AutoSOSMonitor
    mon = AutoSOSMonitor(impact_diff_threshold=50.0)
    t0 = time.time()
    black = np.zeros((240, 320, 3), dtype=np.uint8)
    white = np.full((240, 320, 3), 255, dtype=np.uint8)

    mon.update(black, _dummy_landmarks(), _alert_drowsy(), _alert_distract(), _map_state(55.0), now=t0)
    st = mon.update(white, _dummy_landmarks(), _alert_drowsy(), _alert_distract(), st_stop, now=t0 + 0.1)
    assert st["state"] == AutoSOSMonitor.STATE_COUNTDOWN
    assert st["trigger_type"] == "POSSIBLE_COLLISION"
    assert "impact shake" in st["trigger_reason"].lower()


def test_overlay_renders_auto_sos_banners():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    out1 = draw_hud_overlay(
        frame.copy(), None, {}, {}, {}, {"level": "High", "score": 0.9},
        auto_sos_data={"active": True, "dispatched": False, "remaining_sec": 12.3},
    )
    out2 = draw_hud_overlay(
        frame.copy(), None, {}, {}, {}, {"level": "High", "score": 1.0},
        auto_sos_data={"active": False, "dispatched": True, "remaining_sec": 0.0},
    )
    assert out1.shape == (480, 640, 3)
    assert out2.shape == (480, 640, 3)
