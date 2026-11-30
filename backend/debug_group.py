from female_safety import FemaleSafetyAnalyzer

target_c = [500, 500]
tracks = [
    {"track_id": 1, "bbox": [target_c[0] - 20, target_c[1] - 50, target_c[0] + 20, target_c[1] + 50], "pose": None},
    {"track_id": 2, "bbox": [target_c[0] - 120, target_c[1] - 50, target_c[0] - 80, target_c[1] + 50], "pose": None},
    {"track_id": 3, "bbox": [target_c[0] + 80, target_c[1] - 50, target_c[0] + 120, target_c[1] + 50], "pose": None},
    {"track_id": 4, "bbox": [target_c[0] - 20, target_c[1] - 150, target_c[0] + 20, target_c[1] - 90], "pose": None},
    {"track_id": 5, "bbox": [target_c[0] - 20, target_c[1] + 90, target_c[0] + 20, target_c[1] + 150], "pose": None},
]
analyzer = FemaleSafetyAnalyzer()
feats = analyzer.extract_features(tracks, frame_shape=(1080, 1920))
print("min_dist_norm:", feats.min_distance_norm)
print("surrounding_coverage:", feats.surrounding_coverage)
print("person_count:", feats.person_count)
res = analyzer.analyze(tracks, frame_shape=(1080, 1920))
print("result:", res)
