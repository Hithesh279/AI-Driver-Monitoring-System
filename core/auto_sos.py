"""
Automatic Unresponsive / Crash Auto-SOS Monitor.

Handles the zero-touch emergency scenario where both driver and passenger
lose consciousness and cannot press the manual SOS button.

Multi-signal pre-SOS triggers:
  1. Prolonged eye closure / unresponsiveness (closure_duration_sec >= 8s)
  2. Severe head slump (extreme pitch/roll >= 8s)
  3. Face loss after recent vehicle motion (>15 km/h dropping to stopped)
  4. Sudden deceleration / sharp speed drop (>30 km/h drop in 1-2s),
     optionally paired with a sudden OpenCV camera-shake / impact spike.

Safety flow:
  - Enters a 15-second spoken & visual countdown ("Are you okay?").
  - Aborts immediately if the user clicks Cancel OR shows conscious recovery
    (eyes open & facing forward continuously for 2 seconds).
  - If countdown reaches 0 with no response, emits `should_dispatch=True` so
    the pipeline dispatches the emergency SOS email (bypassing EMAIL_ONLY_ON_SOS)
    and logs `AUTO_EMERGENCY_SOS` to SQLite.
"""

import time
from typing import Any, Dict, Optional

import cv2
import numpy as np

from config import (
    AUTO_SOS_CONSCIOUS_RECOVERY_SEC,
    AUTO_SOS_COUNTDOWN_SEC,
    AUTO_SOS_DECEL_DROP_KMH,
    AUTO_SOS_DECEL_WINDOW_SEC,
    AUTO_SOS_DISPATCH_COOLDOWN_SEC,
    AUTO_SOS_ENABLED,
    AUTO_SOS_EYE_CLOSED_SEC,
    AUTO_SOS_FACE_LOSS_AFTER_MOTION_SEC,
    AUTO_SOS_IMPACT_DIFF_THRESHOLD,
    AUTO_SOS_MIN_MOTION_SPEED_KMH,
    AUTO_SOS_MOTION_MEMORY_SEC,
    AUTO_SOS_SLUMP_PITCH_DEG,
    AUTO_SOS_SLUMP_ROLL_DEG,
    AUTO_SOS_SLUMP_SEC,
)


class AutoSOSMonitor:
    """State machine managing multi-signal crash/unresponsiveness detection and 15s SOS countdown."""

    STATE_IDLE = "IDLE"
    STATE_COUNTDOWN = "COUNTDOWN"
    STATE_DISPATCHED = "DISPATCHED"

    def __init__(
        self,
        enabled: bool = AUTO_SOS_ENABLED,
        countdown_sec: float = AUTO_SOS_COUNTDOWN_SEC,
        eye_closed_sec: float = AUTO_SOS_EYE_CLOSED_SEC,
        slump_sec: float = AUTO_SOS_SLUMP_SEC,
        slump_pitch_deg: float = AUTO_SOS_SLUMP_PITCH_DEG,
        slump_roll_deg: float = AUTO_SOS_SLUMP_ROLL_DEG,
        face_loss_after_motion_sec: float = AUTO_SOS_FACE_LOSS_AFTER_MOTION_SEC,
        min_motion_speed_kmh: float = AUTO_SOS_MIN_MOTION_SPEED_KMH,
        motion_memory_sec: float = AUTO_SOS_MOTION_MEMORY_SEC,
        decel_drop_kmh: float = AUTO_SOS_DECEL_DROP_KMH,
        decel_window_sec: float = AUTO_SOS_DECEL_WINDOW_SEC,
        impact_diff_threshold: float = AUTO_SOS_IMPACT_DIFF_THRESHOLD,
        conscious_recovery_sec: float = AUTO_SOS_CONSCIOUS_RECOVERY_SEC,
        dispatch_cooldown_sec: float = AUTO_SOS_DISPATCH_COOLDOWN_SEC,
    ):
        self.enabled = enabled
        self.countdown_sec = float(countdown_sec)
        self.eye_closed_sec = float(eye_closed_sec)
        self.slump_sec = float(slump_sec)
        self.slump_pitch_deg = float(slump_pitch_deg)
        self.slump_roll_deg = float(slump_roll_deg)
        self.face_loss_after_motion_sec = float(face_loss_after_motion_sec)
        self.min_motion_speed_kmh = float(min_motion_speed_kmh)
        self.motion_memory_sec = float(motion_memory_sec)
        self.decel_drop_kmh = float(decel_drop_kmh)
        self.decel_window_sec = float(decel_window_sec)
        self.impact_diff_threshold = float(impact_diff_threshold)
        self.conscious_recovery_sec = float(conscious_recovery_sec)
        self.dispatch_cooldown_sec = float(dispatch_cooldown_sec)

        self.state = self.STATE_IDLE
        self.trigger_reason = ""
        self.trigger_type = ""
        self.countdown_start_time: Optional[float] = None
        self.last_dispatch_time: float = 0.0
        self.last_cancel_time: float = 0.0
        self.cancel_rearm_sec: float = 10.0

        # Sustained condition timers
        self._slump_start_time: Optional[float] = None
        self._face_loss_start_time: Optional[float] = None
        self._recovery_start_time: Optional[float] = None
        self._last_motion_time: Optional[float] = None
        self._last_motion_speed_kmh: float = 0.0
        self._prev_gray_small: Optional[np.ndarray] = None
        self._last_impact_time: Optional[float] = None
        self._last_impact_score: float = 0.0
        self._last_known_speed_kmh: float = 0.0

    def _compute_impact_score(self, frame: Optional[np.ndarray], now: float) -> float:
        """Computes mean grayscale frame-to-frame difference on a downscaled copy to spot violent shake."""
        if frame is None:
            return 0.0
        try:
            small = cv2.resize(frame, (160, 120))
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
            if self._prev_gray_small is None or self._prev_gray_small.shape != gray.shape:
                self._prev_gray_small = gray
                return 0.0
            diff = cv2.absdiff(gray, self._prev_gray_small)
            score = float(np.mean(diff))
            self._prev_gray_small = gray
            if score >= self.impact_diff_threshold:
                self._last_impact_time = now
                self._last_impact_score = score
            return score
        except Exception:
            return 0.0

    def _reset_trigger_timers(self) -> None:
        self._slump_start_time = None
        self._face_loss_start_time = None
        self._recovery_start_time = None

    def start_countdown(self, reason: str, trigger_type: str = "MANUAL_TEST", now: Optional[float] = None) -> Dict[str, Any]:
        """Manually enters the 15-second Auto-SOS countdown (e.g., for testing or external triggers)."""
        now = time.time() if now is None else now
        self.state = self.STATE_COUNTDOWN
        self.trigger_reason = reason
        self.trigger_type = trigger_type
        self.countdown_start_time = now
        self._recovery_start_time = None
        return self.get_status(now)

    def cancel(self, now: Optional[float] = None, auto_recovered: bool = False) -> Dict[str, Any]:
        """Cancels an active countdown (or clears dispatched status) and briefly suppresses re-arming."""
        now = time.time() if now is None else now
        was_active = self.state in (self.STATE_COUNTDOWN, self.STATE_DISPATCHED)
        self.state = self.STATE_IDLE
        self.trigger_reason = ""
        self.trigger_type = ""
        self.countdown_start_time = None
        self._reset_trigger_timers()
        if was_active:
            self.last_cancel_time = now
        status = self.get_status(now)
        status["cancelled"] = was_active
        status["auto_recovered"] = auto_recovered
        return status

    def _check_triggers(
        self,
        landmarks: Any,
        drowsiness_data: Dict[str, Any],
        distraction_data: Dict[str, Any],
        map_telemetry: Dict[str, Any],
        now: float,
    ) -> Optional[tuple[str, str]]:
        speed_kmh = float(map_telemetry.get("speed_kmh", 0.0))
        if speed_kmh >= self.min_motion_speed_kmh:
            self._last_motion_time = now
            self._last_motion_speed_kmh = speed_kmh
        if speed_kmh > 0.0:
            self._last_known_speed_kmh = speed_kmh

        # 1. Sudden deceleration / impact spike
        decel = map_telemetry.get("sudden_deceleration") or {}
        if decel.get("detected", False):
            drop = float(decel.get("drop_kmh", 0.0))
            from_spd = float(decel.get("from_speed_kmh", 0.0))
            to_spd = float(decel.get("to_speed_kmh", 0.0))
            self._last_known_speed_kmh = from_spd
            impact_recent = (
                self._last_impact_time is not None and (now - self._last_impact_time) <= self.decel_window_sec
            )
            if impact_recent:
                return (
                    "POSSIBLE_COLLISION",
                    f"Sudden deceleration ({from_spd:.0f} -> {to_spd:.0f} km/h, drop {drop:.0f} km/h) with impact shake",
                )
            return (
                "SUDDEN_DECELERATION",
                f"Sudden deceleration ({from_spd:.0f} -> {to_spd:.0f} km/h, drop {drop:.0f} km/h)",
            )

        # 2. Prolonged eye closure / unresponsiveness
        closure_sec = float(drowsiness_data.get("closure_duration_sec", 0.0))
        if drowsiness_data.get("is_eye_closed", False) and closure_sec >= self.eye_closed_sec:
            return (
                "PROLONGED_EYE_CLOSURE",
                f"Eyes closed continuously for {closure_sec:.1f}s with no response",
            )

        # 3. Severe slumped posture (extreme pitch or roll held continuously)
        if landmarks is not None:
            self._face_loss_start_time = None
            pitch = abs(float(distraction_data.get("pitch", 0.0)))
            roll = abs(float(distraction_data.get("roll", 0.0)))
            if pitch >= self.slump_pitch_deg or roll >= self.slump_roll_deg:
                if self._slump_start_time is None:
                    self._slump_start_time = now
                slump_dur = now - self._slump_start_time
                if slump_dur >= self.slump_sec:
                    return (
                        "SEVERE_HEAD_SLUMP",
                        f"Severe head slump detected for {slump_dur:.1f}s (pitch {pitch:.0f}°, roll {roll:.0f}°)",
                    )
            else:
                self._slump_start_time = None
        else:
            # 4. Face loss right after vehicle was in motion and dropped to stopped
            self._slump_start_time = None
            had_recent_motion = (
                self._last_motion_time is not None
                and (now - self._last_motion_time) <= self.motion_memory_sec
            )
            if had_recent_motion and speed_kmh < self.min_motion_speed_kmh:
                if self._face_loss_start_time is None:
                    self._face_loss_start_time = now
                loss_dur = now - self._face_loss_start_time
                if loss_dur >= self.face_loss_after_motion_sec:
                    return (
                        "FACE_LOSS_AFTER_MOTION",
                        f"Driver not visible for {loss_dur:.1f}s after moving at {self._last_motion_speed_kmh:.0f} km/h",
                    )
            else:
                self._face_loss_start_time = None

        return None

    def update(
        self,
        frame: Optional[np.ndarray],
        landmarks: Any,
        drowsiness_data: Dict[str, Any],
        distraction_data: Dict[str, Any],
        map_telemetry: Dict[str, Any],
        now: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Evaluates one pipeline frame and returns the Auto-SOS status and transition flags."""
        now = time.time() if now is None else now
        impact_score = self._compute_impact_score(frame, now)

        should_announce = False
        should_dispatch = False
        auto_cancelled = False

        if not self.enabled:
            status = self.get_status(now)
            status.update({
                "impact_score": round(impact_score, 1),
                "should_announce": False,
                "should_dispatch": False,
                "auto_cancelled": False,
            })
            return status

        if self.state == self.STATE_IDLE:
            # Respect brief re-arm grace after a user explicitly cancels
            in_cancel_grace = (
                self.last_cancel_time > 0.0 and (now - self.last_cancel_time) < self.cancel_rearm_sec
            )
            trigger = self._check_triggers(landmarks, drowsiness_data, distraction_data, map_telemetry, now)
            if trigger is not None and not in_cancel_grace:
                t_type, t_reason = trigger
                self.state = self.STATE_COUNTDOWN
                self.trigger_type = t_type
                self.trigger_reason = t_reason
                self.countdown_start_time = now
                self._recovery_start_time = None
                should_announce = True

        elif self.state == self.STATE_COUNTDOWN:
            # Check conscious recovery: eyes open and facing forward for >= conscious_recovery_sec
            eyes_open = landmarks is not None and not drowsiness_data.get("is_eye_closed", False)
            pitch = abs(float(distraction_data.get("pitch", 0.0)))
            roll = abs(float(distraction_data.get("roll", 0.0)))
            facing_forward = (
                landmarks is not None
                and not distraction_data.get("head_off_road", False)
                and not distraction_data.get("gaze_off_road", False)
                and pitch < self.slump_pitch_deg
                and roll < self.slump_roll_deg
            )

            if eyes_open and facing_forward:
                if self._recovery_start_time is None:
                    self._recovery_start_time = now
                elif (now - self._recovery_start_time) >= self.conscious_recovery_sec:
                    self.cancel(now=now, auto_recovered=True)
                    auto_cancelled = True
            else:
                self._recovery_start_time = None

            # Check if countdown elapsed without cancellation
            if self.state == self.STATE_COUNTDOWN and self.countdown_start_time is not None:
                elapsed = now - self.countdown_start_time
                if elapsed >= self.countdown_sec:
                    if (now - self.last_dispatch_time) >= self.dispatch_cooldown_sec or self.last_dispatch_time == 0.0:
                        self.state = self.STATE_DISPATCHED
                        self.last_dispatch_time = now
                        should_dispatch = True
                    else:
                        # Still within dispatch cooldown — return to idle
                        self.state = self.STATE_IDLE
                        self.countdown_start_time = None

        elif self.state == self.STATE_DISPATCHED:
            # Automatically reset back to IDLE after cooldown so future emergencies are still monitored
            if (now - self.last_dispatch_time) >= self.dispatch_cooldown_sec:
                self.state = self.STATE_IDLE
                self.trigger_reason = ""
                self.trigger_type = ""
                self.countdown_start_time = None
                self._reset_trigger_timers()

        status = self.get_status(now)
        status.update({
            "impact_score": round(impact_score, 1),
            "should_announce": should_announce,
            "should_dispatch": should_dispatch,
            "auto_cancelled": auto_cancelled,
            "last_known_speed_kmh": round(self._last_known_speed_kmh, 1),
        })
        return status

    def get_status(self, now: Optional[float] = None) -> Dict[str, Any]:
        """Returns a JSON-serializable snapshot of the Auto-SOS monitor state."""
        now = time.time() if now is None else now
        remaining = 0.0
        if self.state == self.STATE_COUNTDOWN and self.countdown_start_time is not None:
            remaining = max(0.0, self.countdown_sec - (now - self.countdown_start_time))
        recovery_progress = 0.0
        if self.state == self.STATE_COUNTDOWN and self._recovery_start_time is not None:
            recovery_progress = min(
                1.0, max(0.0, (now - self._recovery_start_time) / max(0.1, self.conscious_recovery_sec))
            )
        return {
            "enabled": self.enabled,
            "state": self.state,
            "active": self.state == self.STATE_COUNTDOWN,
            "dispatched": self.state == self.STATE_DISPATCHED,
            "countdown_sec": self.countdown_sec,
            "remaining_sec": round(remaining, 1),
            "trigger_type": self.trigger_type,
            "trigger_reason": self.trigger_reason,
            "recovery_progress": round(recovery_progress, 2),
        }
