"""Debounce and sentence-building state machine for live webcam ASL inference."""

from __future__ import annotations


class SentenceBuilder:
    """Turns noisy per-frame model predictions into a clean word sentence.

    Rules:
    - If hands are absent, resets the active streak and clears the repeat lock
      after `pause_reset_frames` so the same word can be signed again intentionally.
    - Otherwise requires `streak_required` consecutive frames predicting the same
      word above `confidence_threshold` before appending it to `words`.
    """

    def __init__(
        self,
        confidence_threshold: float = 0.80,
        streak_required: int = 6,
        pause_reset_frames: int = 10,
        max_words: int = 16,
    ) -> None:
        self.confidence_threshold = confidence_threshold
        self.streak_required = streak_required
        self.pause_reset_frames = pause_reset_frames
        self.max_words = max_words

        self.words: list[str] = []
        self._current_candidate: str | None = None
        self._streak: int = 0
        self._no_hand_frames: int = 0
        self._last_locked_word: str | None = None

    def update(self, label: str | None, confidence: float, hands_visible: bool) -> str | None:
        """Process one frame prediction. Returns newly committed word, or None."""
        if not hands_visible:
            self._current_candidate = None
            self._streak = 0
            self._no_hand_frames += 1
            if self._no_hand_frames >= self.pause_reset_frames:
                self._last_locked_word = None
            return None

        self._no_hand_frames = 0
        if label is None or confidence < self.confidence_threshold:
            self._current_candidate = None
            self._streak = 0
            return None

        if label == self._current_candidate:
            self._streak += 1
        else:
            self._current_candidate = label
            self._streak = 1

        if self._streak >= self.streak_required and label != self._last_locked_word:
            self.words.append(label)
            if len(self.words) > self.max_words:
                self.words = self.words[-self.max_words :]
            self._last_locked_word = label
            self._streak = 0
            return label

        return None

    def undo(self) -> None:
        if self.words:
            self.words.pop()
            self._last_locked_word = None

    def clear(self) -> None:
        self.words.clear()
        self._current_candidate = None
        self._streak = 0
        self._last_locked_word = None

    @property
    def sentence(self) -> str:
        return " ".join(self.words)
