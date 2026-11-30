"""
ByteTrack Multi-Object Tracking Algorithm.
Implements Kalman filter motion prediction, persistent track ID assignment,
and two-stage IoU association (Zhang et al., 2022).
"""

from __future__ import annotations

import numpy as np
from typing import List, Tuple, Optional, Any, Dict
from enum import Enum


class TrackState(Enum):
    New = 0
    Tracked = 1
    Lost = 2
    Removed = 3


class KalmanFilter:
    """
    Kalman filter for tracking bounding boxes in image space (8D state).
    State vector: [cx, cy, a, h, vcx, vcy, va, vh]
    where (cx, cy) is box center, a is aspect ratio (w/h), and h is height.
    """

    def __init__(self):
        ndim, dt = 4, 1.0

        # Motion transition matrix F (8x8)
        self._motion_mat = np.eye(2 * ndim, 2 * ndim)
        for i in range(ndim):
            self._motion_mat[i, ndim + i] = dt

        # Measurement projection matrix H (4x8)
        self._update_mat = np.eye(ndim, 2 * ndim)

        # Motion and measurement standard deviations
        self._std_weight_position = 1.0 / 20
        self._std_weight_velocity = 1.0 / 160

    def initiate(self, measurement: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create track from unassociated measurement.
        measurement: [cx, cy, a, h]
        """
        mean_pos = measurement
        mean_vel = np.zeros_like(mean_pos)
        mean = np.r_[mean_pos, mean_vel]

        std = [
            2 * self._std_weight_position * measurement[3],
            2 * self._std_weight_position * measurement[3],
            1e-2,
            2 * self._std_weight_position * measurement[3],
            10 * self._std_weight_velocity * measurement[3],
            10 * self._std_weight_velocity * measurement[3],
            1e-5,
            10 * self._std_weight_velocity * measurement[3],
        ]
        covariance = np.diag(np.square(std))
        return mean, covariance

    def predict(self, mean: np.ndarray, covariance: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Run Kalman filter prediction step."""
        std_pos = [
            self._std_weight_position * mean[3],
            self._std_weight_position * mean[3],
            1e-2,
            self._std_weight_position * mean[3],
        ]
        std_vel = [
            self._std_weight_velocity * mean[3],
            self._std_weight_velocity * mean[3],
            1e-5,
            self._std_weight_velocity * mean[3],
        ]
        motion_cov = np.diag(np.square(np.r_[std_pos, std_vel]))

        mean = np.dot(self._motion_mat, mean)
        covariance = (
            np.linalg.multi_dot((self._motion_mat, covariance, self._motion_mat.T))
            + motion_cov
        )
        return mean, covariance

    def project(self, mean: np.ndarray, covariance: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Project state distribution to measurement space."""
        std = [
            self._std_weight_position * mean[3],
            self._std_weight_position * mean[3],
            1e-1,
            self._std_weight_position * mean[3],
        ]
        innovation_cov = np.diag(np.square(std))

        mean = np.dot(self._update_mat, mean)
        covariance = (
            np.linalg.multi_dot((self._update_mat, covariance, self._update_mat.T))
            + innovation_cov
        )
        return mean, covariance

    def update(
        self, mean: np.ndarray, covariance: np.ndarray, measurement: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Run Kalman filter correction step with incoming measurement."""
        projected_mean, projected_cov = self.project(mean, covariance)

        chol_factor, lower = (
            np.linalg.cholesky(projected_cov),
            True,
        )
        kalman_gain = np.linalg.solve(
            chol_factor,
            np.dot(covariance, self._update_mat.T).T,
        ).T
        kalman_gain = np.linalg.solve(chol_factor.T, kalman_gain.T).T

        innovation = measurement - projected_mean
        new_mean = mean + np.dot(innovation, kalman_gain.T)
        new_covariance = covariance - np.linalg.multi_dot(
            (kalman_gain, projected_cov, kalman_gain.T)
        )
        return new_mean, new_covariance


class STrack:
    """Single Tracklet state representation for ByteTrack."""

    _count = 0

    @classmethod
    def next_id(cls) -> int:
        cls._count += 1
        return cls._count

    @classmethod
    def reset_id(cls):
        cls._count = 0

    def __init__(self, tlbr: Tuple[float, float, float, float], score: float, class_name: str = "person"):
        # tlbr is (x1, y1, x2, y2)
        self._tlbr = np.asarray(tlbr, dtype=np.float32)
        self.score = float(score)
        self.class_name = class_name
        self.track_id = 0
        self.is_activated = False
        self.state = TrackState.New

        self.kalman_filter = KalmanFilter()
        self.mean: Optional[np.ndarray] = None
        self.covariance: Optional[np.ndarray] = None

        self.frame_id = 0
        self.start_frame = 0
        self.tracklet_len = 0

    @property
    def tlbr(self) -> np.ndarray:
        """Get current bounding box (x1, y1, x2, y2)."""
        if self.mean is None:
            return self._tlbr.copy()
        ret = self.mean[:4].copy()
        ret[2] *= ret[3]  # w = a * h
        ret[:2] -= ret[2:] / 2  # top-left x, y
        ret[2:] += ret[:2]      # bottom-right x, y
        return ret

    @staticmethod
    def tlbr_to_xyah(tlbr: np.ndarray) -> np.ndarray:
        """Convert [x1, y1, x2, y2] to [cx, cy, aspect_ratio, height]."""
        ret = np.asarray(tlbr, dtype=np.float32).copy()
        w = max(1e-4, ret[2] - ret[0])
        h = max(1e-4, ret[3] - ret[1])
        ret[0] += w / 2.0
        ret[1] += h / 2.0
        ret[2] = w / h
        ret[3] = h
        return ret

    def activate(self, kalman_filter: KalmanFilter, frame_id: int):
        """Start a new tracklet."""
        self.kalman_filter = kalman_filter
        self.track_id = self.next_id()
        self.mean, self.covariance = self.kalman_filter.initiate(
            self.tlbr_to_xyah(self._tlbr)
        )
        self.tracklet_len = 0
        self.state = TrackState.Tracked
        self.is_activated = True
        self.frame_id = frame_id
        self.start_frame = frame_id

    def re_activate(self, new_track: STrack, frame_id: int, new_id: bool = False):
        """Re-activate lost tracklet."""
        self.mean, self.covariance = self.kalman_filter.update(
            self.mean, self.covariance, self.tlbr_to_xyah(new_track.tlbr)
        )
        self.tracklet_len = 0
        self.state = TrackState.Tracked
        self.is_activated = True
        self.frame_id = frame_id
        if new_id:
            self.track_id = self.next_id()
        self.score = new_track.score

    def update(self, new_track: STrack, frame_id: int):
        """Update active tracklet with new detection measurement."""
        self.frame_id = frame_id
        self.tracklet_len += 1

        new_tlbr = new_track.tlbr
        self.mean, self.covariance = self.kalman_filter.update(
            self.mean, self.covariance, self.tlbr_to_xyah(new_tlbr)
        )
        self.state = TrackState.Tracked
        self.is_activated = True
        self.score = new_track.score

    def predict(self):
        """Advance state prediction."""
        mean_state = self.mean.copy()
        if self.state != TrackState.Tracked:
            mean_state[7] = 0
        self.mean, self.covariance = self.kalman_filter.predict(
            mean_state, self.covariance
        )

    def mark_lost(self):
        self.state = TrackState.Lost

    def mark_removed(self):
        self.state = TrackState.Removed


def compute_iou_matrix(
    atlbrs: List[np.ndarray], btlbrs: List[np.ndarray]
) -> np.ndarray:
    """Compute pairwise IoU matrix between bounding boxes."""
    if len(atlbrs) == 0 or len(btlbrs) == 0:
        return np.zeros((len(atlbrs), len(btlbrs)), dtype=np.float32)

    a = np.ascontiguousarray(atlbrs, dtype=np.float32)
    b = np.ascontiguousarray(btlbrs, dtype=np.float32)

    # a is (N, 4), b is (M, 4)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])

    intersection = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])

    union = area_a[:, None] + area_b[None, :] - intersection
    return np.where(union > 0, intersection / np.maximum(union, 1e-6), 0.0)


def linear_assignment(
    cost_matrix: np.ndarray, thresh: float
) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    """
    Solve linear assignment problem using scipy Hungarian algorithm
    with greedy fallback if scipy is unavailable.
    """
    if cost_matrix.size == 0:
        return [], list(range(cost_matrix.shape[0])), list(range(cost_matrix.shape[1]))

    try:
        from scipy.optimize import linear_sum_assignment
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        matches = []
        unmatched_a = list(range(cost_matrix.shape[0]))
        unmatched_b = list(range(cost_matrix.shape[1]))

        for r, c in zip(row_ind, col_ind):
            if cost_matrix[r, c] <= thresh:
                matches.append((int(r), int(c)))
                if r in unmatched_a:
                    unmatched_a.remove(r)
                if c in unmatched_b:
                    unmatched_b.remove(c)
        return matches, unmatched_a, unmatched_b

    except Exception:
        # Robust greedy fallback
        matches = []
        unmatched_a = set(range(cost_matrix.shape[0]))
        unmatched_b = set(range(cost_matrix.shape[1]))

        # Sort all pairs by cost ascending
        pairs = []
        for r in range(cost_matrix.shape[0]):
            for c in range(cost_matrix.shape[1]):
                if cost_matrix[r, c] <= thresh:
                    pairs.append((cost_matrix[r, c], r, c))
        pairs.sort(key=lambda x: x[0])

        for _, r, c in pairs:
            if r in unmatched_a and c in unmatched_b:
                matches.append((r, c))
                unmatched_a.remove(r)
                unmatched_b.remove(c)

        return matches, sorted(list(unmatched_a)), sorted(list(unmatched_b))


class ByteTracker:
    """
    Production-grade ByteTrack algorithm for multi-person tracking.
    Retains low-confidence detections in a second association step to prevent
    identity switches during occlusion or motion blur.
    """

    def __init__(
        self,
        track_thresh: float = 0.5,
        match_thresh: float = 0.8,
        low_thresh: float = 0.1,
        track_buffer: int = 30,
        frame_rate: int = 30,
        fps: Optional[int] = None,
        **kwargs,
    ):
        if fps is not None:
            frame_rate = fps
        self.track_thresh = track_thresh
        self.match_thresh = match_thresh
        self.low_thresh = low_thresh
        self.track_buffer = track_buffer
        self.frame_rate = frame_rate
        self.fps = frame_rate

        self.tracked_stracks: List[STrack] = []
        self.lost_stracks: List[STrack] = []
        self.removed_stracks: List[STrack] = []

        self.frame_id = 0
        self.kalman_filter = KalmanFilter()
        self.max_time_lost = int(track_buffer)

    def reset(self):
        """Reset tracker state and ID counter."""
        self.tracked_stracks.clear()
        self.lost_stracks.clear()
        self.removed_stracks.clear()
        self.frame_id = 0
        STrack.reset_id()

    def update(
        self,
        detections: List[Any],
        frame_shape: Optional[Tuple[int, int]] = None,
    ) -> List[Any]:
        """
        Process frame detections and assign persistent track IDs.

        Args:
            detections: List of detection objects (Detection or PersonTrack)
                        or dicts with 'bbox' and 'confidence'.
            frame_shape: Optional (height, width) of the current frame.

        Returns:
            The input detections list with `track_id` assigned.
        """
        self.frame_id += 1
        activated_stracks = []
        refind_stracks = []
        lost_stracks = []
        removed_stracks = []

        if not detections:
            # Predict existing tracks even without detections
            for track in self.tracked_stracks:
                track.predict()
                track.mark_lost()
                lost_stracks.append(track)
            self.tracked_stracks = []
            self.lost_stracks.extend(lost_stracks)
            # Remove expired lost tracks
            self.lost_stracks = [
                t for t in self.lost_stracks
                if self.frame_id - t.frame_id <= self.max_time_lost
            ]
            return []

        # 1. Parse incoming detections into high and low score sets
        det_map_high: List[Tuple[STrack, Any]] = []
        det_map_low: List[Tuple[STrack, Any]] = []

        for det in detections:
            bbox = getattr(det, "bbox", None)
            conf = getattr(det, "confidence", 0.0)
            if bbox is None and isinstance(det, dict):
                bbox = det.get("bbox", (0, 0, 0, 0))
                conf = det.get("confidence", 0.0)

            if bbox is None:
                continue

            strack = STrack(bbox, conf, class_name=getattr(det, "class_name", "person"))
            if conf >= self.track_thresh:
                det_map_high.append((strack, det))
            elif conf >= self.low_thresh:
                det_map_low.append((strack, det))

        detections_high = [item[0] for item in det_map_high]
        detections_low = [item[0] for item in det_map_low]

        # 2. Predict current locations of existing tracks
        unconfirmed = []
        tracked_pool = []
        for track in self.tracked_stracks:
            if not track.is_activated:
                unconfirmed.append(track)
            else:
                tracked_pool.append(track)

        track_pool = tracked_pool + self.lost_stracks
        for track in track_pool:
            track.predict()

        # 3. First association: Tracked tracks with High Score detections
        cost_matrix = 1.0 - compute_iou_matrix(
            [t.tlbr for t in track_pool], [d.tlbr for d in detections_high]
        )
        matches, u_track, u_detection = linear_assignment(
            cost_matrix, thresh=self.match_thresh
        )

        for itracked, idet in matches:
            track = track_pool[itracked]
            det_track = detections_high[idet]
            if track.state == TrackState.Tracked:
                track.update(det_track, self.frame_id)
                activated_stracks.append(track)
            else:
                track.re_activate(det_track, self.frame_id, new_id=False)
                refind_stracks.append(track)
            # Propagate track ID back to original detection object
            det_map_high[idet][1].track_id = track.track_id

        # 4. Second association: Remaining active tracks with Low Score detections
        remain_tracked = [
            track_pool[i]
            for i in u_track
            if track_pool[i].state == TrackState.Tracked
        ]
        cost_matrix_low = 1.0 - compute_iou_matrix(
            [t.tlbr for t in remain_tracked], [d.tlbr for d in detections_low]
        )
        matches_low, u_remain_tracked, _ = linear_assignment(
            cost_matrix_low, thresh=0.5
        )

        for itracked, idet in matches_low:
            track = remain_tracked[itracked]
            det_track = detections_low[idet]
            track.update(det_track, self.frame_id)
            activated_stracks.append(track)
            # Propagate track ID back to original low-score detection object
            det_map_low[idet][1].track_id = track.track_id

        # Lost tracks from remaining active tracks
        for it in u_remain_tracked:
            track = remain_tracked[it]
            if track.state != TrackState.Lost:
                track.mark_lost()
                lost_stracks.append(track)

        # 5. Deal with unconfirmed tracks (match with remaining high score detections)
        remaining_high_dets = [detections_high[i] for i in u_detection]
        remaining_high_objs = [det_map_high[i][1] for i in u_detection]

        cost_matrix_unconfirmed = 1.0 - compute_iou_matrix(
            [t.tlbr for t in unconfirmed], [d.tlbr for d in remaining_high_dets]
        )
        matches_unconf, u_unconf, u_remain_high = linear_assignment(
            cost_matrix_unconfirmed, thresh=0.7
        )

        for itracked, idet in matches_unconf:
            unconfirmed[itracked].update(remaining_high_dets[idet], self.frame_id)
            activated_stracks.append(unconfirmed[itracked])
            remaining_high_objs[idet].track_id = unconfirmed[itracked].track_id

        for it in u_unconf:
            track = unconfirmed[it]
            track.mark_removed()
            removed_stracks.append(track)

        # 6. Initialize new tracks from unmatched high score detections
        for idet in u_remain_high:
            track = remaining_high_dets[idet]
            track.activate(self.kalman_filter, self.frame_id)
            activated_stracks.append(track)
            remaining_high_objs[idet].track_id = track.track_id

        # 7. Update tracker state lists
        for track in self.lost_stracks:
            if self.frame_id - track.frame_id > self.max_time_lost:
                track.mark_removed()
                removed_stracks.append(track)

        self.tracked_stracks = [
            t for t in self.tracked_stracks if t.state == TrackState.Tracked
        ]
        self.tracked_stracks.extend(activated_stracks)
        self.tracked_stracks.extend(refind_stracks)

        # Keep tracks unique by track_id
        seen_ids = set()
        unique_tracked = []
        for t in self.tracked_stracks:
            if t.track_id not in seen_ids:
                seen_ids.add(t.track_id)
                unique_tracked.append(t)
        self.tracked_stracks = unique_tracked

        self.lost_stracks = [
            t for t in self.lost_stracks if t.state == TrackState.Lost
        ]
        self.lost_stracks.extend(lost_stracks)
        self.lost_stracks = [
            t for t in self.lost_stracks
            if self.frame_id - t.frame_id <= self.max_time_lost
        ]

        self.removed_stracks.extend(removed_stracks)

        return detections
