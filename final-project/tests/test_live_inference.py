import unittest
from unittest.mock import Mock

import numpy as np

from main import detect_and_draw
from src.live_inference import FeatureBuffer, JOINTS, LiveInference
from src.movement_analyzer import MovementAnalyzer, STABLE_FRAMES
from src.posture_analyzer import PostureAnalyzer
from src.posture_classifier import PostureClassifier
from src.repetition_counter import RepetitionCounter
from src.repetition_history import RepetitionHistory


class LiveTests(unittest.TestCase):
    def setUp(self):
        self.live = LiveInference("squat")
        self.classifier = Mock()
        self.classifier.classify.return_value = {"label": "Bad Form"}
        self.frame = 0
        self.select("squat")

    def select(self, exercise):
        self.counter = RepetitionCounter(exercise, STABLE_FRAMES[exercise])
        self.history = RepetitionHistory()

    def feed(self, angle, n=1, missing=(), elevation=90, interval=1):
        for _ in range(n):
            angles = dict.fromkeys(JOINTS, 120)
            for side in ("left", "right"):
                angles[side + "_knee"] = angle
                angles[side + "_elbow"] = angle
                angles[side + "_shoulder"] = elevation
            for joint in missing:
                angles[joint] = None
            analyzer = PostureAnalyzer()
            if self.counter.exercise == "squat":
                analysis = analyzer.analyze_squat(angles)
            else:
                analysis = analyzer.analyze_shoulder_press(angles)
            analysis["angles"] = angles
            movement = MovementAnalyzer().analyze(analysis)
            result = self.counter.update(movement)
            self.history.observe(self.counter, movement, analysis, result)
            prediction = self.live.update(self.frame / 10, True, analysis,
                                          movement, result, self.classifier)
            self.frame += interval
        return prediction

    def cycle(self, missing=()):
        for angle in (170, 130, 95, 130, 170):
            self.feed(angle, 5, missing)

    def test_standing_cannot_fill_window(self):
        self.feed(170, 200)
        self.assertEqual(self.live.status, self.live.WAITING)
        self.assertLessEqual(len(self.live.samples), 6)
        self.classifier.classify.assert_not_called()

    def test_departure_preserves_start_and_hold(self):
        self.feed(170, 20)
        self.feed(130, 4)
        self.feed(95, 12)
        self.assertEqual(self.live.status, self.live.COLLECTING)
        knees = [row["left_knee"] for _, row in self.live.samples]
        self.assertEqual(knees, [170] * 5 + [130] * 4 + [95] * 12)

    def test_completion_and_feature_order(self):
        self.cycle()
        self.cycle()
        self.cycle()
        self.assertEqual(self.counter.reps, 3)
        self.assertEqual(len(self.history.entries), 3)
        features = self.classifier.classify.call_args.args[0]
        self.assertEqual(list(features), list(PostureClassifier().feature_columns))
        self.assertEqual(features["left_knee_range"], 75)

    def test_isolated_incomplete_motion_expires(self):
        self.feed(170, 10)
        self.feed(130, 6)
        self.feed(170, 40)
        self.assertEqual(self.counter.reps, 0)
        self.assertEqual(self.live.status, self.live.WAITING)
        self.classifier.classify.assert_not_called()

    def test_partial_cycles_need_no_counter_approval(self):
        for _ in range(5):
            self.feed(170, 8)
            self.feed(130, 8)
        self.assertEqual(self.counter.reps, 0)
        self.assertIsNotNone(self.live.prediction)

    def test_primary_coverage(self):
        for _ in range(4):
            self.cycle(("left_hip",))
        self.feed(170)
        self.assertEqual(self.live.status, self.live.INSUFFICIENT)
        self.classifier.classify.assert_not_called()

    def test_other_joints_need_coverage(self):
        for _ in range(4):
            self.cycle(("right_elbow",))
        self.assertEqual(self.live.status, self.live.INSUFFICIENT)
        self.classifier.classify.assert_not_called()

    def test_one_joint_is_insufficient(self):
        for _ in range(4):
            self.cycle(JOINTS[1:])
        self.assertEqual(self.live.status, self.live.INSUFFICIENT)
        self.classifier.classify.assert_not_called()

    def test_coverage_boundaries(self):
        for missing, allowed, joint in [(20, True, "left_hip"), (21, False, "left_hip"),
                                        (50, True, "left_elbow"), (51, False, "left_elbow")]:
            with self.subTest(missing=missing):
                self.setUp()
                self.cycle()
                for i in range(100):
                    self.feed(95 if i % 20 < 10 else 170,
                              missing=(joint,) if i < missing else ())
                self.assertEqual(self.live.prediction is not None, allowed)

    def test_minimum_and_refresh(self):
        self.feed(170, 10)
        self.feed(95, 20)
        self.feed(170, 20)
        self.feed(95, 4)
        self.assertEqual(len(self.live.samples), 49)
        self.classifier.classify.assert_not_called()
        self.feed(95, 10)
        self.classifier.classify.assert_called_once()
        self.feed(95)
        self.assertEqual(self.classifier.classify.call_count, 2)

    def test_equal_treatment_and_idle_expiry(self):
        for label in ("Good Form", "Bad Form"):
            self.classifier.classify.return_value = {"label": label}
            for _ in range(3):
                self.cycle()
            self.assertEqual(self.live.prediction["label"], label)
            self.assertIsNone(self.feed(170, 32))
            self.assertEqual(self.live.status, self.live.WAITING)

    def test_tracking_loss_clears_stale_prediction(self):
        for _ in range(3):
            self.cycle()
        self.assertIsNotNone(self.live.prediction)
        self.assertIsNone(self.feed(170, missing=("left_knee",)))
        self.assertIsNone(self.feed(170, 10, JOINTS))
        self.assertIsNone(self.feed(170))

    def test_slow_sampling_does_not_extend_window(self):
        for _ in range(10):
            self.feed(170, 3, interval=3)
            self.feed(95, 3, interval=3)
        self.assertLessEqual(len(self.live.samples), 34)
        self.assertEqual(self.live.status, self.live.INSUFFICIENT)
        self.classifier.classify.assert_not_called()

    def test_stream_stall(self):
        for _ in range(3):
            self.cycle()
        self.frame += 12
        self.assertIsNone(self.feed(170))
        self.assertEqual(self.live.status, self.live.WAITING)

    def test_reset(self):
        for _ in range(3):
            self.cycle()
        self.live.reset()
        self.assertFalse(self.live.samples)
        self.assertIsNone(self.live.prediction)
        self.assertIsNone(self.live.last_score)

    def test_switch_and_press(self):
        for _ in range(3):
            self.cycle()
        self.select("shoulder")
        self.assertIsNone(self.feed(90, 6))
        self.assertEqual(self.live.exercise, "shoulder")
        self.feed(170, 15, elevation=20)
        self.assertEqual(self.live.status, self.live.WAITING)
        for _ in range(4):
            self.feed(90, 8)
            self.feed(165, 8, elevation=155)
        self.assertIsNotNone(self.live.prediction)
        self.assertEqual(self.live.required[0], "left_elbow")

    def test_raw_inference_and_overlay_alignment(self):
        for recorded in (False, True):
            detector = Mock()
            raw = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
            overlay = raw.copy()
            overlay[0, 0] = 255
            detector.draw_landmarks.return_value = overlay
            result, preview = detect_and_draw(detector, raw, 123, recorded)
            detector.detect.assert_called_once_with(raw, 123)
            self.assertIs(result, detector.detect.return_value)
            detector.draw_landmarks.assert_called_once_with(raw, result)
            np.testing.assert_array_equal(preview, overlay if recorded else overlay[:, ::-1])

    def test_recorded_features_keep_entire_clip(self):
        buffer = FeatureBuffer()
        buffer.add(dict.fromkeys(JOINTS, 10))
        for _ in range(110):
            buffer.add(dict.fromkeys(JOINTS, 160))
        self.assertEqual(buffer.get_features()["left_hip_min"], 10)
        buffer.reset()
        self.assertIsNone(buffer.classify(self.classifier))

    def test_loss_between_samples_removes_prediction(self):
        for _ in range(3):
            self.cycle()
        self.assertIsNotNone(self.live.prediction)
        before = len(self.live.samples)
        self.live.update((self.frame - 0.5) / 10, False, {},
                         {"tracking_valid": False},
                         self.counter.get_result(), self.classifier)
        self.assertIsNone(self.live.prediction)
        self.assertEqual(self.live.status, self.live.INSUFFICIENT)
        self.assertEqual(len(self.live.samples), before)

    def test_missing_statistics_keep_original_imputation_contract(self):
        buffer = FeatureBuffer()
        for angle in (95, None, 155):
            buffer.add({"left_knee": angle})
        features = buffer.get_features()
        self.assertEqual(len(features), 40)
        self.assertEqual(features["left_knee_mean"], 125)
        self.assertEqual(features["left_knee_std"], 30)
        self.assertTrue(np.isnan(features["right_knee_mean"]))
        model = PostureClassifier()
        values = np.array([features[key] for key in model.feature_columns])
        expected = (np.where(np.isnan(values), model.imputer_medians, values)
                    - model.scaler_mean) / model.scaler_scale
        np.testing.assert_allclose(model.preprocess(values)[0], expected, rtol=1e-6)
        self.assertEqual(model.threshold, 0.5)
        self.assertEqual(list(model.class_labels), ["Good Form", "Bad Form"])
