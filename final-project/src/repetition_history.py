"""Temporary rule-based observations for cycles accepted by RepetitionCounter."""

from collections import Counter
from dataclasses import dataclass

from .posture_analyzer import PostureAnalyzer

CLEAR = "No warnings detected"
WARNED = "With posture warnings"
UNCERTAIN = "Uncertain"

# Only these analyzer messages describe a checked posture condition.
WARNING_LABELS = {
    "Try to keep both legs balanced.": "Knee imbalance",
    "Try to keep both arms balanced.": "Elbow imbalance",
    "Raise your arms overhead if comfortable.": "Low arm elevation",
}
REQUIRED = {
    "squat": ("left_knee", "right_knee"),
    "shoulder": ("left_elbow", "right_elbow", "left_shoulder", "right_shoulder"),
}


@dataclass(frozen=True)
class Repetition:
    number: int
    exercise: str
    status: str
    warnings: tuple[str, ...]
    tracking_sufficient: bool


class RepetitionHistory:
    def __init__(self):
        self.reset()

    def reset(self):
        self.entries = []
        self.counts = Counter()
        self._discard_attempt()

    def _discard_attempt(self):
        self._active = False
        self._warnings = {}
        self._sufficient = True

    def observe(self, counter, movement, analysis, result):
        """Call once immediately after each counter update."""
        completed = result["rep_completed"]
        if completed and result["reps"] <= len(self.entries):
            return

        if result["state"] == "waiting_for_start":
            # Initial acquisition or the counter abandoned a lost movement.
            self._discard_attempt()
            return

        if not completed and result["state"] == "waiting_for_target":
            if movement["stage"] == counter.start_stage:
                if counter.candidate_frames >= counter.stable_frames:
                    self._discard_attempt()  # Returned without reaching target.
                # A single noisy start frame can still be part of an attempt.
            elif movement["tracking_valid"]:
                self._active = True

        if not self._active and not completed:
            return

        exercise = result["exercise"]
        angles = analysis["angles"]
        if not movement["tracking_valid"] or not all(
            PostureAnalyzer.is_valid_angle(angles.get(joint))
            for joint in REQUIRED[exercise]
        ):
            self._sufficient = False

        for message in analysis["feedback"]:
            if message in WARNING_LABELS:
                self._warnings[message] = None

        if completed:
            status = CLEAR if self._sufficient else UNCERTAIN
            if self._warnings:
                status = WARNED
            self.entries.append(Repetition(
                result["reps"], exercise, status, tuple(self._warnings),
                self._sufficient
            ))
            self.counts[status] += 1
            self._discard_attempt()

