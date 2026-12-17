import unittest
from unittest.mock import patch

import numpy as np

import main
from src.repetition_history import CLEAR, WARNED, UNCERTAIN, RepetitionHistory


class VideoSummaryTests(unittest.TestCase):
    def render(self, prediction, complete=True):
        history = RepetitionHistory()
        history.entries.extend(range(6))
        history.counts.update({CLEAR: 3, WARNED: 2, UNCERTAIN: 1})
        with patch.object(main, "draw_text", wraps=main.draw_text) as draw:
            panel = main.video_summary("squat", history, prediction,
                                       main.frame_rates(8, 7, 5), complete)
        self.assertEqual(panel.shape, (620, 960, 3))
        return [str(call.args[1]) for call in draw.call_args_list]

    def test_full_video_score_and_totals(self):
        texts = self.render({"label": "Good Form", "bad_form_probability": 0.1818})
        for text in ("Bodyweight Squat", "6", "Good Form", "18.18%",
                     "87.50%", "62.50%", CLEAR, WARNED, UNCERTAIN):
            self.assertIn(text, texts)
        for label, count in ((CLEAR, "3"), (WARNED, "2"), (UNCERTAIN, "1")):
            self.assertEqual(texts[texts.index(label) + 1], count)

    def test_bad_form_uses_same_score(self):
        texts = self.render({"label": "Bad Form", "bad_form_probability": 0.784})
        self.assertIn("Bad Form", texts)
        self.assertIn("78.40%", texts)

    def test_reset_skips_whole_video_label(self):
        texts = self.render(None, complete=False)
        self.assertIn("Skipped after reset", texts)
        self.assertIn("Statistics since reset", texts)
        self.assertIn("N/A", texts)

    def test_no_pose_or_frames(self):
        self.assertEqual(main.frame_rates(0, 0, 0), (0, 0))
        texts = self.render(None)
        self.assertIn("Insufficient pose data", texts)
        self.assertNotIn("Good Form", texts)
        self.assertNotIn("Bad Form", texts)

    def test_summary_waits_for_exit(self):
        panel = np.zeros((2, 2, 3), dtype=np.uint8)
        for key in (ord("q"), ord("Q"), 27):
            with self.subTest(key=key), patch.object(main.cv2, "imshow") as show, \
                    patch.object(main.cv2, "getWindowProperty", return_value=1), \
                    patch.object(main.cv2, "waitKey", side_effect=[-1, ord("r"), key]) as wait:
                main.show_video_summary(panel)
                show.assert_called_once_with("Formly", panel)
                self.assertEqual(wait.call_count, 3)

    def test_window_close_stops_waiting(self):
        with patch.object(main.cv2, "imshow"), \
                patch.object(main.cv2, "getWindowProperty", return_value=0), \
                patch.object(main.cv2, "waitKey", side_effect=[-1]):
            main.show_video_summary(None)
