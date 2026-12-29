"""Improved LocalAgreement-2 streaming stabilizer for fluent, duplicate-free live Whisper."""

from __future__ import annotations

import re

from eduscribe.schemas import TranscriptSegment

WordItem = tuple[float, float, str]

HALLUCINATION_EXACT = {
    "you", "bye", "thank you", "thanks", "okay", "uh", "um", "mm", "hmm",
    "music", "applause", "thank you for watching", "thanks for watching",
    "please subscribe", "subscribe to my channel",
}


def normalize_token(word: str) -> str:
    return re.sub(r"[^a-z0-9\u0980-\u09FF]+", "", word.lower())


def is_hallucination(text: str) -> bool:
    cleaned = re.sub(r"[\s.!?,;:\-\[\]()]+", " ", text.lower()).strip()
    return (not cleaned) or (cleaned in HALLUCINATION_EXACT)


def longest_common_prefix(prev_words: list[WordItem], curr_words: list[WordItem]) -> int:
    n = min(len(prev_words), len(curr_words))
    k = 0
    while k < n:
        p = normalize_token(prev_words[k][2])
        c = normalize_token(curr_words[k][2])
        if not p and not c:
            k += 1
            continue
        if p != c:
            break
        k += 1
    return k


def _drop_boundary_overlap(existing: list[WordItem], incoming: list[WordItem], max_overlap: int = 4) -> list[WordItem]:
    if not existing or not incoming:
        return incoming
    max_k = min(max_overlap, len(existing), len(incoming))
    for k in range(max_k, 0, -1):
        if [normalize_token(w[2]) for w in existing[-k:]] == [normalize_token(w[2]) for w in incoming[:k]]:
            if any(normalize_token(w[2]) for w in incoming[:k]):
                return incoming[k:]
    return incoming


def join_words(words: list[WordItem]) -> str:
    if not words:
        return ""
    raw = " ".join(w[2].strip() for w in words if w[2].strip())
    raw = re.sub(r"\s+([,.!?;:])", r"\1", raw)
    return re.sub(r"\s+", " ", raw).strip()


def build_rolling_prompt(committed: list[TranscriptSegment], max_words: int = 45) -> str:
    if not committed:
        return ""
    words: list[str] = []
    for seg in reversed(committed):
        words = seg.text.split() + words
        if len(words) >= max_words:
            words = words[-max_words:]
            break
    return " ".join(words).strip()


class LocalAgreementStabilizer:
    """Commits words when 2 consecutive passes agree, with stall & duplicate protection."""

    def __init__(self, max_segment_words: int = 24, max_segment_seconds: float = 8.0) -> None:
        self.max_segment_words = max_segment_words
        self.max_segment_seconds = max_segment_seconds
        self.prev_hypothesis: list[WordItem] = []
        self.pending_words: list[WordItem] = []
        self._recent_committed_words: list[WordItem] = []
        self.last_committed_end: float = 0.0
        self._next_seg_id: int = 0
        self._no_commit_streak: int = 0

    def _emit_ready_segments(self, force_all: bool = False) -> list[TranscriptSegment]:
        emitted: list[TranscriptSegment] = []
        if not self.pending_words:
            return emitted
        cut_idx = 0
        for i, (_, we, wt) in enumerate(self.pending_words):
            seg_len = (i - cut_idx) + 1
            seg_dur = we - self.pending_words[cut_idx][0]
            ends_sentence = wt.strip().endswith((".", "?", "!"))
            if ends_sentence or seg_len >= self.max_segment_words or seg_dur >= self.max_segment_seconds:
                slice_words = self.pending_words[cut_idx : i + 1]
                text = join_words(slice_words)
                if text and not is_hallucination(text):
                    emitted.append(TranscriptSegment(
                        id=self._next_seg_id,
                        start=round(slice_words[0][0], 2),
                        end=round(slice_words[-1][1], 2),
                        text=text,
                    ))
                    self._next_seg_id += 1
                    self._recent_committed_words = (self._recent_committed_words + slice_words)[-8:]
                cut_idx = i + 1
        if force_all and cut_idx < len(self.pending_words):
            slice_words = self.pending_words[cut_idx:]
            text = join_words(slice_words)
            if text and not is_hallucination(text):
                emitted.append(TranscriptSegment(
                    id=self._next_seg_id,
                    start=round(slice_words[0][0], 2),
                    end=round(slice_words[-1][1], 2),
                    text=text,
                ))
                self._next_seg_id += 1
                self._recent_committed_words = (self._recent_committed_words + slice_words)[-8:]
            cut_idx = len(self.pending_words)
        self.pending_words = self.pending_words[cut_idx:]
        return emitted

    def update(self, hypothesis_words: list[WordItem]) -> tuple[list[TranscriptSegment], str, float]:
        fresh = [w for w in hypothesis_words if w[1] > self.last_committed_end + 0.05 and w[2].strip()]
        anchor_tail = self.pending_words[-6:] if self.pending_words else self._recent_committed_words[-6:]
        fresh = _drop_boundary_overlap(anchor_tail, fresh)
        if not fresh:
            return [], join_words(self.pending_words), self.last_committed_end
        if not self.prev_hypothesis:
            self.prev_hypothesis = fresh
            self._no_commit_streak = 0
            return [], join_words(self.pending_words + fresh), self.last_committed_end

        k = longest_common_prefix(self.prev_hypothesis, fresh)
        if k == 0 and len(fresh) >= 3 and len(self.prev_hypothesis) >= 2:
            self._no_commit_streak += 1
            if self._no_commit_streak >= 2:
                commit_n = max(1, len(fresh) - 2)
                agreed, tail = fresh[:commit_n], fresh[commit_n:]
                self.pending_words.extend(agreed)
                self.last_committed_end = max(self.last_committed_end, agreed[-1][1])
                self.prev_hypothesis = tail
                self._no_commit_streak = 0
                return self._emit_ready_segments(False), join_words(self.pending_words + tail), self.last_committed_end
            self.prev_hypothesis = fresh
            return [], join_words(self.pending_words + fresh), self.last_committed_end

        agreed, tail = fresh[:k], fresh[k:]
        if agreed:
            self._no_commit_streak = 0
            self.pending_words.extend(agreed)
            self.last_committed_end = max(self.last_committed_end, agreed[-1][1])
            self.prev_hypothesis = tail
        else:
            self._no_commit_streak += 1
            self.prev_hypothesis = fresh
        return self._emit_ready_segments(False), join_words(self.pending_words + tail), self.last_committed_end

    def flush(self, reset_cutoff_sec: float | None = None) -> list[TranscriptSegment]:
        if self.prev_hypothesis:
            fresh = [w for w in self.prev_hypothesis if w[1] > self.last_committed_end + 0.05 and w[2].strip()]
            anchor_tail = self.pending_words[-6:] if self.pending_words else self._recent_committed_words[-6:]
            fresh = _drop_boundary_overlap(anchor_tail, fresh)
            self.pending_words.extend(fresh)
            if fresh:
                self.last_committed_end = max(self.last_committed_end, fresh[-1][1])
            self.prev_hypothesis = []
        self._no_commit_streak = 0
        if reset_cutoff_sec is not None:
            self.last_committed_end = max(self.last_committed_end, reset_cutoff_sec)
        return self._emit_ready_segments(True)

    def reset_for_trim(self, new_offset_sec: float) -> None:
        self.prev_hypothesis = [w for w in self.prev_hypothesis if w[1] > new_offset_sec + 0.03]