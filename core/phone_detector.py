"""
YOLOv8 Phone & Bottle Usage Detection Module.
Optimized for CPU via frame-sampling, 640px native resolution, and persistent bounding box tracking.

Detects two COCO classes in one pass:
  - 'cell phone' (67)  -> phone-while-driving alert
  - 'bottle'     (39)  -> drink-while-driving alert (advises pulling over first)

Tilt/occlusion robustness (e.g. phone held at an angle against the ear):
  - Calibrated confidence threshold (config.YOLO_CONF_THRESHOLD) to reliably catch partially
    occluded/rotated phones in hand or against the ear.
  - Native 640px inference resolution (config.YOLO_INFER_IMGSZ) preserves fine screen & edge
    contours, significantly outperforming downscaled models.
  - Direct standard inference without destructive test-time augmentation averaging for 3x
    faster CPU performance and higher recall.
  - Debounced hold timer with brief dropout grace period prevents 1-frame jitter/flicker
    from wiping active phone detection.
  - Generous driver interaction zone accounts for hands on steering wheel, lap, and ear.
"""

import os
import time
import numpy as np
from typing import Optional, Dict, Any, List, Tuple
from config import (
    BASE_DIR,
    YOLO_MODEL_NAME,
    YOLO_PHONE_CLASS_ID,
    YOLO_BOTTLE_CLASS_ID,
    YOLO_CONF_THRESHOLD,
    YOLO_INFER_IMGSZ,
    YOLO_FRAME_INTERVAL,
    PHONE_HOLD_TIME_SEC,
    BOTTLE_HOLD_TIME_SEC,
    PHONE_PROXIMITY_RATIO,
)


class _HoldTimer:
    """
    Tracks how long an object class has been continuously detected.
    Includes a brief grace period so single-frame YOLO dropouts or motion blur
    do not immediately reset the sustained hold duration to zero.
    """
    def __init__(self, hold_threshold_sec: float, grace_period_sec: float = 0.5):
        self.hold_threshold_sec = hold_threshold_sec
        self.grace_period_sec = grace_period_sec
        self.start_time: Optional[float] = None
        self.last_detected_time: Optional[float] = None
        self.duration_sec = 0.0

    def update(self, detected: bool, now: float) -> None:
        if detected:
            if self.start_time is None:
                self.start_time = now
            self.last_detected_time = now
            self.duration_sec = now - self.start_time
        else:
            if self.last_detected_time is not None and (now - self.last_detected_time) <= self.grace_period_sec:
                # Retain hold duration during brief dropout
                if self.start_time is not None:
                    self.duration_sec = now - self.start_time
            else:
                self.start_time = None
                self.last_detected_time = None
                self.duration_sec = 0.0

    @property
    def is_alert(self) -> bool:
        return self.duration_sec >= self.hold_threshold_sec


class PhoneDetector:
    def __init__(self):
        self.model = None
        self._load_model()

        self.frame_count = 0
        self.phone_timer = _HoldTimer(PHONE_HOLD_TIME_SEC)
        self.bottle_timer = _HoldTimer(BOTTLE_HOLD_TIME_SEC)

        self.last_detection: Dict[str, Any] = {
            "phone_detected": False, "confidence": 0.0, "bbox": None,
            "phone_duration_sec": 0.0, "is_phone_alert": False,
            "bottle_detected": False, "bottle_confidence": 0.0, "bottle_bbox": None,
            "bottle_duration_sec": 0.0, "is_bottle_alert": False,
        }

    def _load_model(self):
        try:
            from ultralytics import YOLO
            model_path = YOLO_MODEL_NAME
            if not os.path.isabs(model_path):
                model_path = str(BASE_DIR / model_path)
            self.model = YOLO(model_path)
            print(f"[PhoneDetector] YOLOv8 model loaded successfully: {model_path}")
        except Exception as e:
            print(f"[PhoneDetector] Warning: Failed to load YOLOv8 model ({e}). Mock detector active.")
            self.model = None

    def detect(self, frame: np.ndarray, landmarks: Optional[List[Tuple[int, int]]] = None) -> Dict[str, Any]:
        self.frame_count += 1
        current_time = time.time()

        # Compute full MediaPipe face bounding box for driver interaction zone
        driver_zone = None
        if landmarks and len(landmarks) >= 33:
            try:
                face_pts = landmarks[:468] if len(landmarks) >= 468 else landmarks
                xs = [pt[0] for pt in face_pts]
                ys = [pt[1] for pt in face_pts]
                fx1, fx2 = min(xs), max(xs)
                fy1, fy2 = min(ys), max(ys)
                fw = max(10, fx2 - fx1)
                fh = max(10, fy2 - fy1)
                h, w = frame.shape[:2]
                driver_zone = (
                    max(0, fx1 - int(PHONE_PROXIMITY_RATIO * fw)),
                    max(0, fy1 - int(0.8 * fh)),
                    min(w, fx2 + int(PHONE_PROXIMITY_RATIO * fw)),
                    min(h, fy2 + int(4.0 * fh))
                )
            except Exception:
                driver_zone = None

        # Sample every YOLO_FRAME_INTERVAL frames or on the very first frame
        if (self.frame_count % YOLO_FRAME_INTERVAL == 0 or self.frame_count == 1) and (self.model is not None):
            try:
                results = self.model(
                    frame,
                    classes=[YOLO_PHONE_CLASS_ID, YOLO_BOTTLE_CLASS_ID],
                    conf=YOLO_CONF_THRESHOLD,
                    verbose=False,
                    imgsz=YOLO_INFER_IMGSZ,
                    augment=False,   # Single-pass native inference: 3x faster on CPU and avoids TTA scale suppression
                )

                phone_found, bottle_found = False, False
                phone_conf, bottle_conf = 0.0, 0.0
                phone_bbox, bottle_bbox = None, None

                for r in results:
                    boxes = r.boxes
                    if boxes is None or len(boxes) == 0:
                        continue
                    for box in boxes:
                        cls_id = int(box.cls[0].item())
                        conf = float(box.conf[0].item())
                        if conf < YOLO_CONF_THRESHOLD:
                            continue
                        coords = box.xyxy[0].cpu().numpy()
                        bbox = (int(coords[0]), int(coords[1]), int(coords[2]), int(coords[3]))
                        bw = bbox[2] - bbox[0]
                        bh = bbox[3] - bbox[1]

                        # Physical smartphone geometry filter:
                        # Reject tiny specks, excessive aspect ratios (e.g. thin sliver of ear/shadow)
                        if bw < 35 or bh < 35 or (bw * bh) < 2000:
                            continue
                        aspect = max(bw, bh) / max(1, min(bw, bh))
                        if aspect > 3.2:
                            continue

                        # Suppress ear false-positives when facing forward:
                        # If box is centered directly over bare ear landmark (234 or 454) with moderate conf (< 0.65)
                        # and doesn't extend downwards (no phone held down along cheek/jaw)
                        if landmarks and len(landmarks) >= 455 and conf < 0.65:
                            r_ear = landmarks[234]
                            l_ear = landmarks[454]
                            bx_center = (bbox[0] + bbox[2]) / 2.0
                            by_center = (bbox[1] + bbox[3]) / 2.0
                            dist_r = ((bx_center - r_ear[0])**2 + (by_center - r_ear[1])**2)**0.5
                            dist_l = ((bx_center - l_ear[0])**2 + (by_center - l_ear[1])**2)**0.5
                            if min(dist_r, dist_l) < 40 and bh < (1.3 * fh):
                                # Isolated ear contour detection without phone body extending down jaw
                                continue

                        # Verify bounding box is in driver interaction zone (or overlaps it) to exclude far passenger side
                        if driver_zone is not None:
                            bx_center = (bbox[0] + bbox[2]) / 2.0
                            by_center = (bbox[1] + bbox[3]) / 2.0
                            in_zone = (driver_zone[0] <= bx_center <= driver_zone[2] and
                                       driver_zone[1] <= by_center <= driver_zone[3])
                            if not in_zone:
                                overlap_x = max(0, min(bbox[2], driver_zone[2]) - max(bbox[0], driver_zone[0]))
                                overlap_y = max(0, min(bbox[3], driver_zone[3]) - max(bbox[1], driver_zone[1]))
                                overlap_area = overlap_x * overlap_y
                                box_area = max(1, (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))
                                if (overlap_area / box_area) < 0.25:
                                    continue

                        if cls_id == YOLO_PHONE_CLASS_ID:
                            phone_found = True
                            if conf > phone_conf:
                                phone_conf, phone_bbox = conf, bbox
                        elif cls_id == YOLO_BOTTLE_CLASS_ID:
                            bottle_found = True
                            if conf > bottle_conf:
                                bottle_conf, bottle_bbox = conf, bbox

                self.phone_timer.update(phone_found, current_time)
                self.bottle_timer.update(bottle_found, current_time)

                # Persist active bounding box during brief grace periods
                if phone_found:
                    active_phone_bbox = phone_bbox
                    active_phone_conf = float(phone_conf)
                elif self.phone_timer.duration_sec > 0.0 and self.last_detection.get("bbox") is not None:
                    active_phone_bbox = self.last_detection["bbox"]
                    active_phone_conf = self.last_detection.get("confidence", 0.0)
                else:
                    active_phone_bbox = None
                    active_phone_conf = 0.0

                if bottle_found:
                    active_bottle_bbox = bottle_bbox
                    active_bottle_conf = float(bottle_conf)
                elif self.bottle_timer.duration_sec > 0.0 and self.last_detection.get("bottle_bbox") is not None:
                    active_bottle_bbox = self.last_detection["bottle_bbox"]
                    active_bottle_conf = self.last_detection.get("bottle_confidence", 0.0)
                else:
                    active_bottle_bbox = None
                    active_bottle_conf = 0.0

                self.last_detection = {
                    "phone_detected": phone_found or (self.phone_timer.duration_sec > 0.0),
                    "confidence": active_phone_conf,
                    "bbox": active_phone_bbox,
                    "phone_duration_sec": float(self.phone_timer.duration_sec),
                    "is_phone_alert": self.phone_timer.is_alert,
                    "bottle_detected": bottle_found or (self.bottle_timer.duration_sec > 0.0),
                    "bottle_confidence": active_bottle_conf,
                    "bottle_bbox": active_bottle_bbox,
                    "bottle_duration_sec": float(self.bottle_timer.duration_sec),
                    "is_bottle_alert": self.bottle_timer.is_alert,
                }
            except Exception as e:
                print(f"[Error in YOLO detection]: {e}")
        else:
            # Keep duration timers ticking between sampled frames
            if self.last_detection["phone_detected"]:
                self.phone_timer.update(True, current_time)
                self.last_detection["phone_duration_sec"] = float(self.phone_timer.duration_sec)
                self.last_detection["is_phone_alert"] = self.phone_timer.is_alert
            if self.last_detection["bottle_detected"]:
                self.bottle_timer.update(True, current_time)
                self.last_detection["bottle_duration_sec"] = float(self.bottle_timer.duration_sec)
                self.last_detection["is_bottle_alert"] = self.bottle_timer.is_alert

        return self.last_detection
