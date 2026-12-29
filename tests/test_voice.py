"""Checks for finding a voice between other sounds."""

import numpy as np
import pytest

from shape_ai.speech.voice import (
    BLOCK_SIZE, SAMPLE_RATE, VoiceDetector, all_quiet, blocks, cut_question, front_voice,
    has_speech, question_ended
)

NOISE, VOICE = 0.05, 0.95  # what the network says about a block


def sound(*parts: tuple[float, float, float]) -> tuple[list[float], list[float]]:
    """Parts of (seconds, how surely a voice, how loud)."""
    voices: list[float] = []
    levels: list[float] = []
    for seconds, voice, level in parts:
        voices += [voice] * blocks(seconds)
        levels += [level] * blocks(seconds)
    return voices, levels


SILENCE = (0.5, NOISE, 0.002)
QUESTION = (1.0, VOICE, 0.08)


@pytest.mark.parametrize(
    ("parts", "ended"),
    [
        ([(3.0, NOISE, 0.002)], False),  # nothing said yet: wait a bit longer
        ([(5.1, NOISE, 0.002)], True),  # give up
        ([(5.1, NOISE, 0.3)], True),  # loud noise is not a voice either
        ([SILENCE, QUESTION, (0.4, NOISE, 0.002)], False),  # a pause between words
        ([SILENCE, QUESTION, (1.1, NOISE, 0.002)], True),
        ([SILENCE, QUESTION, (1.1, NOISE, 0.1)], True),  # a running tap goes on
        ([SILENCE, QUESTION, (1.1, VOICE, 0.01)], True),  # a television goes on
        ([(10.1, VOICE, 0.08)], True),  # never quiet
    ],
)
def test_the_end_of_a_question_is_noticed(parts, ended: bool):
    assert question_ended(*sound(*parts)) is ended


def test_a_quiet_question_counts():
    assert has_speech(*sound(SILENCE, (1.0, VOICE, 0.004), SILENCE))


def test_only_the_question_is_kept():
    television = (2.0, VOICE, 0.01)
    voices, levels = sound(television, QUESTION, television)
    recording = np.zeros(len(voices) * BLOCK_SIZE, np.float32)
    seconds = len(cut_question(recording, voices, levels)) / SAMPLE_RATE
    assert 1.4 < seconds < 1.8  # the question, and 0.3 seconds before and after


def test_everybody_has_finished_only_when_the_softer_voices_have_too():
    talking, _ = sound(SILENCE, QUESTION, (1.5, VOICE, 0.01))
    assert not all_quiet(talking)
    assert all_quiet(talking + [NOISE] * blocks(1.0))
    assert all_quiet(talking * 5)  # a television: stop after ten seconds


def test_no_sound_at_all():
    assert not len(front_voice([], []))
    assert not question_ended([], [])


def test_the_real_network_hears_no_voice_in_noise():
    detector = VoiceDetector()
    noise = np.random.default_rng(0).normal(0, 0.05, (60, BLOCK_SIZE)).astype(np.float32)
    assert max(detector.voice(block) for block in noise) < 0.5
