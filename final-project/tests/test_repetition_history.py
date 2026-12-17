import unittest

from src.movement_analyzer import MovementAnalyzer, STABLE_FRAMES
from src.posture_analyzer import PostureAnalyzer
from src.repetition_counter import RepetitionCounter
from src.repetition_history import CLEAR, UNCERTAIN, WARNED, RepetitionHistory


class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.history = RepetitionHistory()
        self.posture = PostureAnalyzer()
        self.movement = MovementAnalyzer()
        self.select("squat")

    def select(self, exercise):
        self.counter = RepetitionCounter(exercise, STABLE_FRAMES[exercise])
        self.history.reset()

    def frame(self, left, right, shoulder=90, times=1):
        for _ in range(times):
            if self.counter.exercise == "squat":
                angles = {"left_knee": left, "right_knee": right}
                analysis = self.posture.analyze_squat(angles)
            else:
                angles = dict(left_elbow=left, right_elbow=right,
                              left_shoulder=shoulder, right_shoulder=shoulder)
                analysis = self.posture.analyze_shoulder_press(angles)
            analysis["angles"] = angles
            movement = self.movement.analyze(analysis)
            result = self.counter.update(movement)
            self.args = self.counter, movement, analysis, result
            self.history.observe(*self.args)
            self.assertEqual(self.counter.reps, len(self.history.entries))
            self.assertEqual(self.counter.reps, sum(self.history.counts.values()))

    def stand(self):
        self.frame(170, 170, times=2)

    def finish(self):
        self.frame(95, 95, times=2)
        self.stand()

    def test_normal_instructions_are_not_warnings(self):
        self.stand()
        self.frame(130, 130)
        self.finish()
        entry = self.history.entries[0]
        self.assertEqual((entry.number, entry.exercise, entry.status), (1, "squat", CLEAR))
        self.assertFalse(entry.warnings)

    def test_warning_before_target(self):
        self.stand()
        self.frame(110, 150)
        self.finish()
        entry = self.history.entries[0]
        self.assertEqual(entry.status, WARNED)
        self.assertEqual(entry.warnings, ("Try to keep both legs balanced.",))

    def test_multiple_press_warnings(self):
        self.select("shoulder")
        self.frame(90, 90, times=3)
        self.frame(170, 170, 125)
        self.frame(145, 175, 160, times=3)
        self.frame(90, 90, times=3)
        self.assertEqual(self.history.entries[0].warnings, (
            "Raise your arms overhead if comfortable.",
            "Try to keep both arms balanced.",
        ))

    def test_repeated_messages(self):
        self.stand()
        self.frame(90, 120, times=6)
        self.stand()
        self.assertEqual(len(self.history.entries[0].warnings), 1)

    def test_one_side_insufficient_even_when_counter_tracks(self):
        self.stand()
        self.frame(None, 95, times=2)
        self.stand()
        self.assertEqual(self.history.entries[0].status, UNCERTAIN)

    def test_short_tracking_gap(self):
        self.stand()
        self.frame(130, 130)
        self.frame(None, None)
        self.finish()
        self.assertEqual(self.history.entries[0].status, UNCERTAIN)

    def test_observed_warning_survives_gap(self):
        self.stand()
        self.frame(110, 150)
        self.frame(None, None)
        self.finish()
        self.assertEqual(self.history.entries[0].status, WARNED)
        self.assertFalse(self.history.entries[0].tracking_sufficient)

    def test_incomplete(self):
        self.stand()
        self.frame(100, 100, times=3)
        self.assertFalse(self.history.entries)

    def test_abandoned_on_tracking_loss(self):
        self.stand()
        self.frame(90, 120, times=2)
        self.frame(None, None, times=10)
        self.stand()
        self.finish()
        self.assertEqual([e.status for e in self.history.entries], [CLEAR])

    def test_partial_return_clears_attempt(self):
        self.stand()
        self.frame(110, 150)
        self.stand()
        self.finish()
        self.assertEqual(self.history.entries[0].status, CLEAR)

    def test_consecutive_and_summary(self):
        self.stand()
        for left in (110, None, 130):
            self.frame(left, 150 if left == 110 else 130)
            self.finish()
        self.assertEqual(self.history.counts, {CLEAR: 1, WARNED: 1, UNCERTAIN: 1})
        self.assertEqual([e.number for e in self.history.entries], [1, 2, 3])

    def test_idle_warning(self):
        self.stand()
        self.frame(145, 175, times=5)
        self.finish()
        self.assertEqual(self.history.entries[0].status, CLEAR)

    def test_reset_mid_attempt(self):
        self.stand()
        self.finish()
        self.frame(110, 150)
        self.counter.reset()
        self.history.reset()
        self.stand()
        self.finish()
        self.assertEqual(self.history.counts, {CLEAR: 1})

    def test_switch(self):
        self.stand()
        self.finish()
        self.select("shoulder")
        self.frame(90, 90, times=3)
        self.frame(170, 170, 160, times=3)
        self.frame(90, 90, times=3)
        self.assertEqual([e.exercise for e in self.history.entries], ["shoulder"])

    def test_duplicate_notification(self):
        self.stand()
        self.finish()
        self.history.observe(*self.args)
        self.assertEqual(len(self.history.entries), 1)

    def test_counter_still_requires_stability(self):
        self.stand()
        self.frame(95, 95)
        self.stand()
        self.assertEqual(self.counter.reps, 0)
        self.finish()
        self.assertEqual(self.counter.reps, 1)

