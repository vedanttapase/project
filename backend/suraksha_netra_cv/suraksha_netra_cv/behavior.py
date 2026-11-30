"""
Abnormal Activity and Behavioural Feature Extractor for Suraksha Netra CV.
Calculates track-level kinematics (velocity, acceleration, abrupt trajectory change, loitering)
and crowd-level dynamics (inter-person distance, aggregation, panic dispersion).
"""

from __future__ import annotations

import math
import collections
from typing import List, Dict, Tuple, Optional, Any, Set
import numpy as np

from .models import MovementFeatures, PersonTrack


class BehaviorExtractor:
    """
    Extracts kinematic and crowd-level behavioral features from tracked detections.
    Tracks velocity, acceleration, directional changes, loitering, and crowd dispersion.
    """

    def __init__(
        self,
        fps: float = 30.0,
        running_speed_threshold: float = 12.0,       # Pixels per frame
        abrupt_angle_threshold: float = 65.0,        # Degrees
        loiter_time_threshold_sec: float = 10.0,     # Seconds in localized area
        loiter_radius_px: float = 45.0,              # Pixel radius boundary
        history_len: int = 45,                       # History buffer frames (~1.5 sec)
    ):
        self.fps = max(1.0, float(fps))
        self.running_speed_threshold = running_speed_threshold
        self.abrupt_angle_threshold = abrupt_angle_threshold
        self.loiter_time_threshold_sec = loiter_time_threshold_sec
        self.loiter_radius_px = loiter_radius_px
        self.history_len = history_len

        # track_id -> deque of (cx, cy, frame_idx, speed, heading)
        self.track_history: Dict[int, collections.deque] = {}
        # track_id -> (initial_cx, initial_cy, start_frame_idx)
        self.track_origins: Dict[int, Tuple[float, float, int]] = {}

        self.prev_mean_inter_distance: Optional[float] = None
        self.frame_idx = 0

    def reset(self):
        """Reset internal history and state."""
        self.track_history.clear()
        self.track_origins.clear()
        self.prev_mean_inter_distance = None
        self.frame_idx = 0

    def process(
        self,
        detections: List[Any],
        frame_shape: Optional[Tuple[int, int]] = None,
    ) -> Tuple[List[Any], Dict[str, Any]]:
        """
        Process current frame detections and update with behavioral features.

        Args:
            detections: List of PersonTrack or Detection objects.
            frame_shape: (height, width) of the video frame.

        Returns:
            Tuple of:
            - Updated detections list with .movement attached.
            - Frame-level metrics dictionary:
                {
                    'abnormal_activity_score': float,
                    'abnormal_reasons': List[str],
                    'crowd_density': float,
                    'crowd_dispersion_rate': float,
                    'mean_inter_person_distance': float,
                }
        """
        self.frame_idx += 1
        current_track_ids: Set[int] = set()
        centroids: List[Tuple[float, float]] = []

        running_count = 0
        abrupt_count = 0
        loitering_count = 0

        # 1. Update individual track movement kinematics
        for det in detections:
            bbox = getattr(det, "bbox", (0, 0, 0, 0))
            track_id = getattr(det, "track_id", None)
            x1, y1, x2, y2 = bbox
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            centroids.append((cx, cy))

            # Default movement features
            mf = MovementFeatures()

            if track_id is not None:
                current_track_ids.add(track_id)

                if track_id not in self.track_origins:
                    self.track_origins[track_id] = (cx, cy, self.frame_idx)

                if track_id not in self.track_history:
                    self.track_history[track_id] = collections.deque(maxlen=self.history_len)

                hist = self.track_history[track_id]

                if len(hist) > 0:
                    prev_cx, prev_cy, prev_f, prev_speed, prev_heading = hist[-1]
                    df = max(1, self.frame_idx - prev_f)
                    vx = (cx - prev_cx) / df
                    vy = (cy - prev_cy) / df
                    speed = math.hypot(vx, vy)
                    heading = (math.degrees(math.atan2(vy, vx)) + 360.0) % 360.0

                    # Acceleration
                    accel = (speed - prev_speed) / df

                    # Trajectory change angle delta
                    heading_diff = abs(heading - prev_heading)
                    if heading_diff > 180.0:
                        heading_diff = 360.0 - heading_diff

                    is_abrupt = (
                        heading_diff >= self.abrupt_angle_threshold
                        and speed >= 2.5
                        and prev_speed >= 2.5
                    )
                    is_running = speed >= self.running_speed_threshold

                    # Loitering calculation
                    orig_cx, orig_cy, orig_f = self.track_origins[track_id]
                    dist_from_origin = math.hypot(cx - orig_cx, cy - orig_cy)
                    duration_sec = (self.frame_idx - orig_f) / self.fps

                    if dist_from_origin <= self.loiter_radius_px and duration_sec >= self.loiter_time_threshold_sec:
                        loiter_duration = duration_sec
                        loitering_count += 1
                    else:
                        loiter_duration = 0.0
                        if dist_from_origin > self.loiter_radius_px:
                            # Re-anchor origin to new position
                            self.track_origins[track_id] = (cx, cy, self.frame_idx)

                    if is_running:
                        running_count += 1
                    if is_abrupt:
                        abrupt_count += 1

                    mf = MovementFeatures(
                        velocity=speed,
                        vx=vx,
                        vy=vy,
                        acceleration=accel,
                        heading=heading,
                        trajectory_change=heading_diff,
                        loiter_duration_seconds=loiter_duration,
                        is_running=is_running,
                        is_abrupt_movement=is_abrupt,
                    )

                    hist.append((cx, cy, self.frame_idx, speed, heading))
                else:
                    hist.append((cx, cy, self.frame_idx, 0.0, 0.0))

            # Assign movement features to detection object
            det.movement = mf

        # Clean up stale track histories
        stale_ids = [tid for tid in self.track_history if tid not in current_track_ids]
        for tid in stale_ids:
            # Drop after 60 frames inactive
            if self.track_history[tid] and (self.frame_idx - self.track_history[tid][-1][2] > 60):
                del self.track_history[tid]
                self.track_origins.pop(tid, None)

        # 2. Crowd Spatial Analysis: Inter-person distances & Dispersion
        n_people = len(centroids)
        mean_inter_dist = 0.0
        dispersion_rate = 0.0

        if n_people >= 2:
            pts = np.array(centroids, dtype=np.float32)
            # Pairwise Euclidean distance
            diff = pts[:, None, :] - pts[None, :, :]
            dists = np.sqrt(np.sum(diff ** 2, axis=-1))
            # Upper triangle without diagonal
            triu_idx = np.triu_indices(n_people, k=1)
            pairwise = dists[triu_idx]
            mean_inter_dist = float(np.mean(pairwise)) if len(pairwise) > 0 else 0.0

            if self.prev_mean_inter_distance is not None:
                dispersion_rate = mean_inter_dist - self.prev_mean_inter_distance
            self.prev_mean_inter_distance = mean_inter_dist
        else:
            self.prev_mean_inter_distance = None

        # Crowd Density
        crowd_density = 0.0
        if frame_shape and frame_shape[0] > 0 and frame_shape[1] > 0:
            frame_area = frame_shape[0] * frame_shape[1]
            crowd_density = float(n_people / (frame_area / 10000.0))  # people per 10k sq pixels

        # 3. Combined Abnormal Activity Score Computation
        reasons = []
        score = 0.0

        # Factor A: Running / Panic Velocity
        if n_people > 0:
            running_ratio = running_count / n_people
            if running_count > 1 and running_ratio >= 0.5:
                score += 0.35
                reasons.append("multiple_people_running")
            elif running_count >= 1:
                score += 0.20
                reasons.append("person_running")

        # Factor B: Abrupt Trajectory Changes (scuffles, evasive maneuvers)
        if abrupt_count >= 2:
            score += 0.30
            reasons.append("multiple_abrupt_trajectory_changes")
        elif abrupt_count == 1:
            score += 0.15
            reasons.append("abrupt_trajectory_change")

        # Factor C: Rapid Crowd Dispersion (Panic Stampede)
        if dispersion_rate >= 8.0 and n_people >= 3:
            score += 0.35
            reasons.append("rapid_crowd_dispersion_panic")

        # Factor D: Rapid Crowd Aggregation (Brawl / Gathering)
        if dispersion_rate <= -6.0 and n_people >= 3:
            score += 0.25
            reasons.append("sudden_crowd_aggregation")

        # Factor E: Loitering
        if loitering_count >= 1:
            score += 0.15
            reasons.append("loitering_detected")

        abnormal_activity_score = min(1.0, max(0.0, score))

        metrics = {
            "abnormal_activity_score": abnormal_activity_score,
            "abnormal_reasons": reasons,
            "crowd_density": crowd_density,
            "crowd_dispersion_rate": dispersion_rate,
            "mean_inter_person_distance": mean_inter_dist,
        }

        return detections, metrics
