import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock, patch

import numpy as np

import main
from src.repetition_history import CLEAR, WARNED, UNCERTAIN, RepetitionHistory


class WebcamSummaryTests(unittest.TestCase):
    def test_webcam_statistics_and_warning_categories(self):
        history = RepetitionHistory()
        history.entries.extend(range(6))
        history.counts.update({CLEAR: 3, WARNED: 2, UNCERTAIN: 1})
        with patch.object(main, "draw_text", wraps=main.draw_text) as draw:
            main.video_summary("shoulder", history, None, (95, 85), True,
                               webcam_stats=(12.5, 16.8))
        labels = [str(call.args[1]) for call in draw.call_args_list]
        for label, value in (("Total repetitions", "6"), (CLEAR, "3"),
                             (WARNED, "2"), (UNCERTAIN, "1"),
                             ("Pose detection rate", "95.00%"),
                             ("Valid tracking rate", "85.00%"),
                             ("PROCESSING FPS", "16.80")):
            self.assertEqual(labels[labels.index(label) + 1], value)
        self.assertIn("Standing Shoulder Press", labels)
        self.assertNotRegex(" ".join(labels).lower(), r"mlp|bad.form|good form|samples|bilateral")

    def test_finish_does_not_accumulate_or_classify_again(self):
        for label, score, key in (("Good Form", 0.2, 27), ("Bad Form", 0.8, ord("q"))):
            with self.subTest(label=label):
                live = Mock()
                live.update.return_value = {"label": label, "bad_form_probability": score}
                capture = Mock()
                capture.get.return_value = 30
                capture.read.return_value = True, np.zeros((120, 160, 3), np.uint8)
                detector = Mock()
                detector.detect.return_value.pose_landmarks = []
                detector.detect.return_value.pose_world_landmarks = []
                detector.draw_landmarks.return_value = capture.read.return_value[1]
                output = io.StringIO()
                with (patch("sys.argv", ["main.py"]),
                      patch.object(main.cv2, "VideoCapture", return_value=capture),
                      patch.object(main.cv2, "namedWindow"),
                      patch.object(main.cv2, "imshow"),
                      patch.object(main.cv2, "destroyAllWindows"),
                      patch.object(main.cv2, "waitKey", side_effect=[key, 27]),
                      patch.object(main, "PoseDetector", return_value=detector),
                      patch.object(main, "FeatureBuffer") as buffer,
                      patch.object(main, "PostureClassifier") as classifier,
                      patch.object(main, "LiveInference", return_value=live),
                      patch.object(main, "create_panel", wraps=main.create_panel) as panel,
                      patch.object(main, "video_summary", wraps=main.video_summary) as summary,
                      redirect_stdout(output)):
                    main.main()
                live.update.assert_called_once()
                self.assertEqual(panel.call_args.args[8]["label"], label)
                buffer.assert_not_called()
                classifier.return_value.classify.assert_not_called()
                summary.assert_called_once()
                self.assertIsNone(summary.call_args.args[2])
                self.assertIn("Processing FPS:", output.getvalue())
                self.assertNotRegex(output.getvalue().lower(), r"mlp|bad.form|good form|samples")
