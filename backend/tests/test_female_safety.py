import pytest
from female_safety import (
    FemaleSafetyAnalyzer,
    FemaleSafetyCategory,
    FemaleSafetyAlertLevel,
    FemaleSafetyResult,
    InteractionFeatureVector,
)


def test_female_safety_solitary_person():
    analyzer = FemaleSafetyAnalyzer()
    tracks = [{"track_id": 1, "bbox": [100, 100, 200, 300], "pose": None}]
    res = analyzer.analyze(tracks, frame_shape=(1080, 1920))
    assert res.category == FemaleSafetyCategory.NORMAL_ACTIVITY
    assert res.alert_level == FemaleSafetyAlertLevel.LOW
    assert not res.requires_human_verification
    assert res.confidence >= 0.90


def test_female_safety_normal_two_people_distant():
    analyzer = FemaleSafetyAnalyzer()
    tracks = [
        {"track_id": 1, "bbox": [100, 100, 200, 300], "pose": None},
        {"track_id": 2, "bbox": [1200, 100, 1300, 300], "pose": None},
    ]
    res = analyzer.analyze(tracks, frame_shape=(1080, 1920))
    assert res.category == FemaleSafetyCategory.NORMAL_ACTIVITY
    assert res.alert_level == FemaleSafetyAlertLevel.LOW
    assert not res.requires_human_verification


def test_female_safety_normal_conversation_close():
    """Two people sitting or standing in normal conversation without aggressive limb contact."""
    analyzer = FemaleSafetyAnalyzer()
    tracks = [
        {"track_id": 1, "bbox": [500, 200, 600, 500], "pose": {"tilt_angle": 5.0, "keypoints": []}},
        {"track_id": 2, "bbox": [650, 200, 750, 500], "pose": {"tilt_angle": 4.0, "keypoints": []}},
    ]
    res = analyzer.analyze(tracks, frame_shape=(1080, 1920))
    assert res.category == FemaleSafetyCategory.NORMAL_ACTIVITY
    assert res.alert_level == FemaleSafetyAlertLevel.LOW
    assert not res.requires_human_verification


def test_female_safety_consensual_handshake():
    """Consensual handshake with upright posture must evaluate to NORMAL_ACTIVITY / LOW."""
    analyzer = FemaleSafetyAnalyzer()
    kps1 = [[0, 0, 0]] * 17
    kps2 = [[0, 0, 0]] * 17
    # Wrists meeting midway between persons
    kps1[10] = [580, 350, 0.9]  # Right wrist of person 1
    kps2[9] = [585, 350, 0.9]   # Left wrist of person 2
    # Upright torsos
    kps1[5] = [520, 250, 0.9]
    kps1[6] = [560, 250, 0.9]
    kps2[5] = [610, 250, 0.9]
    kps2[6] = [650, 250, 0.9]

    tracks = [
        {"track_id": 1, "bbox": [500, 200, 580, 600], "pose": {"keypoints": kps1, "tilt_angle": 5.0}},
        {"track_id": 2, "bbox": [590, 200, 670, 600], "pose": {"keypoints": kps2, "tilt_angle": 5.0}},
    ]
    res = analyzer.analyze(tracks, frame_shape=(1080, 1920))
    assert res.category == FemaleSafetyCategory.NORMAL_ACTIVITY
    assert res.alert_level == FemaleSafetyAlertLevel.LOW
    assert not res.requires_human_verification
    assert "handshake" in res.explainability_factors[0].lower()


def test_female_safety_consensual_hug():
    """Consensual hug / embrace with upright posture must evaluate to NORMAL_ACTIVITY / LOW."""
    analyzer = FemaleSafetyAnalyzer()
    kps1 = [[0, 0, 0]] * 17
    kps2 = [[0, 0, 0]] * 17
    # Close mutual torso
    kps1[5] = [540, 250, 0.9]
    kps1[6] = [570, 250, 0.9]
    kps1[11] = [540, 350, 0.9]
    kps1[12] = [570, 350, 0.9]

    kps2[5] = [560, 250, 0.9]
    kps2[6] = [590, 250, 0.9]
    kps2[11] = [560, 350, 0.9]
    kps2[12] = [590, 350, 0.9]

    tracks = [
        {"track_id": 1, "bbox": [530, 200, 590, 600], "pose": {"keypoints": kps1, "tilt_angle": 8.0}},
        {"track_id": 2, "bbox": [550, 200, 610, 600], "pose": {"keypoints": kps2, "tilt_angle": 8.0}},
    ]
    res = analyzer.analyze(tracks, frame_shape=(1080, 1920))
    assert res.category == FemaleSafetyCategory.NORMAL_ACTIVITY
    assert res.alert_level == FemaleSafetyAlertLevel.LOW
    assert not res.requires_human_verification
    assert "hug" in res.explainability_factors[0].lower()


def test_female_safety_forced_restraint_trigger():
    """Wrist proximity + target body tilt triggers FORCED_RESTRAINT and CRITICAL alert."""
    analyzer = FemaleSafetyAnalyzer()
    kps1 = [[0, 0, 0]] * 17
    kps2 = [[0, 0, 0]] * 17
    # Person 1 wrist at (550, 300)
    kps1[10] = [550, 300, 0.9]
    # Person 2 wrist at (552, 302)
    kps2[9] = [552, 302, 0.9]
    # Person 2 torso
    kps2[5] = [580, 250, 0.9]
    kps2[6] = [620, 250, 0.9]
    kps2[11] = [580, 350, 0.9]
    kps2[12] = [620, 350, 0.9]

    tracks = [
        {"track_id": 1, "bbox": [500, 200, 580, 500], "pose": {"keypoints": kps1, "tilt_angle": 10.0}},
        {"track_id": 2, "bbox": [550, 200, 650, 500], "pose": {"keypoints": kps2, "tilt_angle": 42.0}},
    ]
    res = analyzer.analyze(tracks, frame_shape=(1080, 1920))
    assert res.category == FemaleSafetyCategory.FORCED_RESTRAINT
    assert res.alert_level == FemaleSafetyAlertLevel.CRITICAL
    assert res.requires_human_verification
    assert "restraint" in res.explainability_factors[0].lower()


def test_female_safety_group_intimidation():
    """3 or more individuals encircling a central target."""
    analyzer = FemaleSafetyAnalyzer()
    target_c = [500, 500]
    tracks = [
        {"track_id": 1, "bbox": [target_c[0] - 20, target_c[1] - 50, target_c[0] + 20, target_c[1] + 50], "pose": None},
        {"track_id": 2, "bbox": [target_c[0] - 120, target_c[1] - 50, target_c[0] - 80, target_c[1] + 50], "pose": None},
        {"track_id": 3, "bbox": [target_c[0] + 80, target_c[1] - 50, target_c[0] + 120, target_c[1] + 50], "pose": None},
        {"track_id": 4, "bbox": [target_c[0] - 20, target_c[1] - 150, target_c[0] + 20, target_c[1] - 90], "pose": None},
        {"track_id": 5, "bbox": [target_c[0] - 20, target_c[1] + 90, target_c[0] + 20, target_c[1] + 150], "pose": None},
    ]
    res = analyzer.analyze(tracks, frame_shape=(1080, 1920))
    assert res.category == FemaleSafetyCategory.GROUP_INTIMIDATION
    assert res.alert_level in (FemaleSafetyAlertLevel.HIGH, FemaleSafetyAlertLevel.CRITICAL)
    assert res.requires_human_verification


def test_female_safety_possible_sexual_violence_ground_pinning():
    """Target prone on ground (tilt >= 70 deg) with aggressive reach triggers POSSIBLE_SEXUAL_VIOLENCE."""
    analyzer = FemaleSafetyAnalyzer()
    kps1 = [[0, 0, 0]] * 17
    kps2 = [[0, 0, 0]] * 17
    # Person 1 arm reaching down
    kps1[10] = [550, 450, 0.9]
    # Person 2 lying prone on ground at y=460
    kps2[5] = [520, 460, 0.9]
    kps2[6] = [580, 460, 0.9]
    kps2[11] = [520, 460, 0.9]
    kps2[12] = [580, 460, 0.9]

    tracks = [
        {"track_id": 1, "bbox": [500, 200, 600, 480], "pose": {"keypoints": kps1, "tilt_angle": 15.0}},
        {"track_id": 2, "bbox": [480, 450, 620, 520], "pose": {"keypoints": kps2, "tilt_angle": 78.0}},
    ]
    res = analyzer.analyze(tracks, frame_shape=(1080, 1920))
    assert res.category == FemaleSafetyCategory.POSSIBLE_SEXUAL_VIOLENCE
    assert res.alert_level == FemaleSafetyAlertLevel.CRITICAL
    assert res.requires_human_verification
    assert "pinning" in res.explainability_factors[0].lower()


def test_female_safety_active_pursuit():
    """Following a target closely with high directional alignment and approach velocity triggers PURSUIT."""
    analyzer = FemaleSafetyAnalyzer()
    # Feed 3 frames of history showing person 1 chasing person 2
    for step in range(3):
        tracks = [
            {"track_id": 1, "bbox": [100 + step * 40, 300, 180 + step * 40, 500], "pose": None},
            {"track_id": 2, "bbox": [250 + step * 30, 300, 330 + step * 30, 500], "pose": None},
        ]
        res = analyzer.analyze(tracks, frame_shape=(1080, 1920))

    assert res.category == FemaleSafetyCategory.PURSUIT
    assert res.alert_level == FemaleSafetyAlertLevel.HIGH
    assert res.requires_human_verification


def test_female_safety_pipeline_forced_restraint_escalation():
    """Verify CameraEventPipeline creates a critical incident after 3 frames of forced restraint."""
    from tests.support import StoreFixture
    from event_pipeline import CameraEventPipeline
    from event_engine import TrackObservation
    from risk_engine import RiskEngine
    import numpy as np
    import cv2

    fx = StoreFixture()
    try:
        store = fx.store
        cam_id = store.add_camera("Campus Gate", "0")["id"]
        pipeline = CameraEventPipeline(store, cam_id, risk_engine=RiskEngine())

        kps1 = [[0, 0, 0]] * 17
        kps2 = [[0, 0, 0]] * 17
        kps1[10] = [550, 300, 0.9]
        kps2[9] = [552, 302, 0.9]
        kps2[5] = [580, 250, 0.9]
        kps2[6] = [620, 250, 0.9]
        kps2[11] = [580, 350, 0.9]
        kps2[12] = [620, 350, 0.9]

        frame = np.full((240, 320, 3), 120, dtype=np.uint8)
        cv2.rectangle(frame, (10, 10), (60, 60), (0, 255, 0), 2)
        tracks = [
            TrackObservation(1, (100, 100, 150, 200), 0.9),
            TrackObservation(2, (110, 100, 160, 200), 0.9),
        ]

        # Structure inference result containing female_safety result
        analyzer = FemaleSafetyAnalyzer()
        det_tracks = [
            {"track_id": 1, "bbox": [500, 200, 580, 500], "pose": {"keypoints": kps1, "tilt_angle": 10.0}},
            {"track_id": 2, "bbox": [550, 200, 650, 500], "pose": {"keypoints": kps2, "tilt_angle": 42.0}},
        ]
        fs_res = analyzer.analyze(det_tracks, frame_shape=(1080, 1920))

        class MockInferenceResult:
            def __init__(self, fs):
                self.violence_probability = 0.60
                self.abnormal_activity_score = 0.50
                self.fall_alert = False
                self.person_count = 2
                self.detections = []
                self.female_safety = fs

        mock_res = MockInferenceResult(fs_res)

        created = []
        for t in (100.0, 100.1, 100.2):
            res = pipeline.process(frame, tracks, timestamp=t, inference_result=mock_res)
            created.extend(res)

        assert len(created) >= 1
        incident = created[0]
        assert incident["type"] == "physical_violence"
        assert incident["severity"] == "Critical"
        details = incident["events"][0]["details"]
        assert details["human_verification"] is True
        assert details["female_safety_category"] == "FORCED_RESTRAINT"
        assert details["female_safety_alert_level"] == "CRITICAL"
    finally:
        fx.close()


def test_female_safety_pipeline_hug_handshake_suppression():
    """Verify consensual hug/handshake produces 0 incidents in the pipeline."""
    from tests.support import StoreFixture
    from event_pipeline import CameraEventPipeline
    from event_engine import TrackObservation
    from risk_engine import RiskEngine
    import numpy as np
    import cv2

    fx = StoreFixture()
    try:
        store = fx.store
        cam_id = store.add_camera("Campus Gate", "0")["id"]
        pipeline = CameraEventPipeline(store, cam_id, risk_engine=RiskEngine())

        kps1 = [[0, 0, 0]] * 17
        kps2 = [[0, 0, 0]] * 17
        kps1[10] = [580, 350, 0.9]
        kps2[9] = [585, 350, 0.9]
        kps1[5] = [520, 250, 0.9]
        kps1[6] = [560, 250, 0.9]
        kps2[5] = [610, 250, 0.9]
        kps2[6] = [650, 250, 0.9]

        frame = np.full((240, 320, 3), 120, dtype=np.uint8)
        tracks = [
            TrackObservation(1, (100, 100, 150, 200), 0.9),
            TrackObservation(2, (110, 100, 160, 200), 0.9),
        ]

        analyzer = FemaleSafetyAnalyzer()
        det_tracks = [
            {"track_id": 1, "bbox": [500, 200, 580, 600], "pose": {"keypoints": kps1, "tilt_angle": 5.0}},
            {"track_id": 2, "bbox": [590, 200, 670, 600], "pose": {"keypoints": kps2, "tilt_angle": 5.0}},
        ]
        fs_res = analyzer.analyze(det_tracks, frame_shape=(1080, 1920))

        class MockInferenceResult:
            def __init__(self, fs):
                self.violence_probability = 0.05
                self.abnormal_activity_score = 0.05
                self.fall_alert = False
                self.person_count = 2
                self.detections = []
                self.female_safety = fs

        mock_res = MockInferenceResult(fs_res)

        created = []
        for t in (100.0, 100.1, 100.2, 100.3):
            res = pipeline.process(frame, tracks, timestamp=t, inference_result=mock_res)
            created.extend(res)

        assert len(created) == 0
        assert len(store.list_incidents()) == 0
    finally:
        fx.close()
