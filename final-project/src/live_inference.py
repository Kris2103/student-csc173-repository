"""Shared feature statistics and webcam-only eligibility checks."""

import math
from collections import deque

import numpy as np

from .repetition_counter import EXERCISE_STAGES

# Joint names
JOINTS = [
    "left_knee",
    "right_knee",
    "left_hip",
    "right_hip",
    "left_elbow",
    "right_elbow",
    "left_shoulder",
    "right_shoulder"
]

# Feature extraction settings
SAMPLE_FPS = 10
WINDOW_SECONDS = 10
MIN_SAMPLES = 50


# Store joint angles for MLP classification
class FeatureBuffer:
    """Aggregate a full recording or an already eligible live window."""

    def __init__(self):

        self.reset()

    def reset(self):

        self.samples = {
            joint: []
            for joint in JOINTS
        }

    def add(self, angles):

        for joint in JOINTS:

            angle = angles.get(joint)

            if angle is None or not np.isfinite(angle):
                angle = np.nan

            self.samples[joint].append(angle)

    def get_features(self):

        features = {}

        for joint in JOINTS:

            values = np.asarray(
                self.samples[joint],
                dtype=float
            )

            # Remove missing joint angles
            values = values[np.isfinite(values)]

            if len(values) == 0:

                statistics = {
                    "min": np.nan,
                    "max": np.nan,
                    "mean": np.nan,
                    "std": np.nan,
                    "range": np.nan
                }

            else:

                statistics = {
                    "min": np.min(values),
                    "max": np.max(values),
                    "mean": np.mean(values),
                    "std": np.std(values),
                    "range": np.max(values) - np.min(values)
                }

            for name, value in statistics.items():

                features[f"{joint}_{name}"] = value

        return features

    def classify(self, classifier):
        features = self.get_features()

        if not any(
            np.isfinite(value)
            for value in features.values()
        ):
            return None

        return classifier.classify(features)


class LiveInference:
    """Score recent movement only. No decisions here depend on the model score."""

    WAITING = "Waiting for exercise movement"
    COLLECTING = "Collecting movement data"
    INSUFFICIENT = "Insufficient movement data"
    START_CONTEXT = 0.5
    STILL_SECONDS = 3.0
    MOTION_DEGREES = 10
    REFRESH = 1.0
    REQUIRED_FRACTION = 0.8
    OTHER_FRACTION = 0.5

    def __init__(self, exercise):
        self.reset(exercise)

    def reset(self, exercise=None):
        if exercise is not None:
            self.exercise = exercise
        self.required = (
            ("left_knee", "right_knee", "left_hip", "right_hip")
            if self.exercise == "squat" else
            ("left_elbow", "right_elbow", "left_shoulder", "right_shoulder")
        )
        self.other = tuple(key for key in JOINTS if key not in self.required)
        self.samples = deque(maxlen=SAMPLE_FPS * WINDOW_SECONDS)
        self.start_angle = None
        self.started = None
        self.reference = None
        self.last_motion = None
        self.last_frame = None
        self.last_score = None
        self.prediction = None
        self.status = self.WAITING
        self.covered = 0

    def _unavailable(self, status):
        self.status = status
        self.prediction = None
        self.last_score = None

    def _sample(self, now, analysis, movement, result):
        angles = analysis["angles"]
        tracked = movement["tracking_valid"]
        # A squat reduces knee angle. A press raises the upper arms; elbow
        # extension alone could also mean simply lowering the arms to rest.
        position = None
        if tracked:
            position = (-analysis["primary_angle"] if self.exercise == "squat"
                        else analysis["secondary_angle"])
        at_start = movement["stage"] == EXERCISE_STAGES[self.exercise][0]

        if self.last_motion is None:
            if tracked and at_start and result["state"] == "waiting_for_target":
                self.start_angle = position
            elif (tracked and self.start_angle is not None
                  and position - self.start_angle >= self.MOTION_DEGREES):
                self.last_motion = now
                self.reference = position
                self.started = now

            # Keep only a short lead-in while waiting for an actual departure.
            while self.samples and now - self.samples[0][0] > self.START_CONTEXT:
                self.samples.popleft()
            if not tracked:
                self.start_angle = None
        elif tracked and abs(position - self.reference) >= self.MOTION_DEGREES:
            self.last_motion = now
            self.reference = position

        self.samples.append((now, angles))

    def update(self, now, sampled, analysis, movement, result, classifier):
        """Check freshness every frame, but append only on scheduled sample frames."""
        if result["exercise"] != self.exercise:
            self.reset(result["exercise"])
        stalled = self.last_frame is not None and now - self.last_frame >= self.REFRESH
        idle = self.last_motion is not None and now - self.last_motion >= self.STILL_SECONDS
        if stalled or idle or result["state"] == "waiting_for_start":
            self.reset()
        self.last_frame = now
        if sampled:
            self._sample(now, analysis, movement, result)

        while self.samples and now - self.samples[0][0] >= WINDOW_SECONDS:
            self.samples.popleft()

        if self.last_motion is None:
            status = self.WAITING if movement["tracking_valid"] else self.INSUFFICIENT
            return self._unavailable(status)

        rows = [row for _, row in self.samples]
        total = len(rows)
        self.covered = sum(all(available(row, key) for key in self.required)
                           for row in rows)
        if not movement["tracking_valid"] or not all(
            available(analysis["angles"], key) for key in self.required
        ):
            return self._unavailable(self.INSUFFICIENT)
        if total < MIN_SAMPLES:
            status = (self.INSUFFICIENT if now - self.started >= WINDOW_SECONDS
                      else self.COLLECTING)
            return self._unavailable(status)

        # Bilateral measurements must co-occur. Also protect the other four
        # inputs from being represented by a handful of frames or only medians.
        if not self.sufficient(total, self.covered, {
            key: sum(available(row, key) for row in rows) for key in self.other
        }):
            return self._unavailable(self.INSUFFICIENT)

        if self.last_score is None or now - self.last_score >= self.REFRESH:
            buffer = FeatureBuffer()
            for row in rows:
                buffer.add(row)
            self.prediction = buffer.classify(classifier)
            self.last_score = now
            self.status = self.prediction["label"]
        return self.prediction

    def sufficient(self, total, covered, other_counts):
        return (covered >= max(MIN_SAMPLES, self.REQUIRED_FRACTION * total)
                and all(other_counts[key] >= self.OTHER_FRACTION * total
                        for key in self.other))


def available(angles, key):
    value = angles.get(key)
    return value is not None and math.isfinite(value)
