"""Unit tests for LocalAgreement-2 streaming stabilizer and rolling prompt builder."""

from eduscribe.live.streaming import (
    LocalAgreementStabilizer,
    build_rolling_prompt,
    longest_common_prefix,
)
from eduscribe.schemas import TranscriptSegment


def test_lcp_ignores_case_and_punctuation():
    h1 = [(0.0, 0.4, "Hello"), (0.4, 0.8, "Students,"), (0.8, 1.2, "welcome")]
    h2 = [(0.0, 0.4, "hello"), (0.4, 0.8, "students"), (0.8, 1.2, "today")]
    assert longest_common_prefix(h1, h2) == 2


def test_la2_commits_only_agreed_prefix_and_flushes():
    stab = LocalAgreementStabilizer(max_segment_words=20, max_segment_seconds=10.0)
    h1 = [(0.0, 0.4, "Gradient"), (0.4, 0.9, "descent"), (0.9, 1.3, "is"), (1.3, 1.7, "fast.")]
    emitted1, prov1, commit1 = stab.update(h1)
    assert emitted1 == []  # First pass cannot commit yet
    assert "Gradient" in prov1
    assert commit1 == 0.0

    # Second pass agrees on first 3 words, changes 4th word
    h2 = [(0.0, 0.4, "Gradient"), (0.4, 0.9, "descent"), (0.9, 1.3, "is"), (1.3, 1.9, "iterative.")]
    emitted2, prov2, commit2 = stab.update(h2)
    assert commit2 == 1.3
    assert "iterative." in prov2

    # Third pass confirms sentence ending -> emits full sentence!
    h3 = [(1.3, 1.9, "iterative.")]
    emitted3, prov3, commit3 = stab.update(h3)
    assert len(emitted3) == 1
    assert emitted3[0].text == "Gradient descent is iterative."
    assert emitted3[0].start == 0.0
    assert emitted3[0].end == 1.9

    # Flush remaining tail if any
    assert stab.flush() == []


def test_build_rolling_prompt_respects_max_words():
    segs = [
        TranscriptSegment(id=0, start=0.0, end=2.0, text="one two three four five"),
        TranscriptSegment(id=1, start=2.0, end=4.0, text="six seven eight nine ten"),
    ]
    prompt = build_rolling_prompt(segs, max_words=4)
    assert prompt == "seven eight nine ten"