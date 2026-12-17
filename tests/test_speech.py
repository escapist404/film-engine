"""Unit tests for pluggable multilingual speech alignment and tokenization."""
from __future__ import annotations

import math
import unittest

import numpy as np

from film_engine.audio.speech import (
    ALIGNER_BACKENDS,
    TTS_BACKENDS,
    _alignment_units,
    align,
    aligner_id,
    register_aligner_backend,
    register_tts_backend,
)
from film_engine.audio.timeline import display_tokens, subtitles, token_key


def _voiced_pcm(sr: int = 48000, pre_s: float = 0.1, voice_s: float = 1.2, post_s: float = 0.1) -> np.ndarray:
    n_pre, n_voice, n_post = round(pre_s * sr), round(voice_s * sr), round(post_s * sr)
    t = np.arange(n_voice) / sr
    tone = (0.3 * np.sin(2 * math.pi * 220.0 * t) * 32767).astype(np.int16)
    return np.concatenate([np.zeros(n_pre, np.int16), tone, np.zeros(n_post, np.int16)])


class SpeechTests(unittest.TestCase):
    def test_display_tokens_en_and_zh(self):
        self.assertEqual(display_tokens("Hello world, 33.1% ready.", "en"), ["Hello", "world,", "33.1%", "ready."])
        self.assertEqual(
            display_tokens("欢迎来到示例短片。", "zh"),
            ["欢", "迎", "来", "到", "示", "例", "短", "片。"],
        )
        self.assertEqual(token_key("片。", "zh"), "片")
        self.assertEqual(token_key("33.1%", "en"), "331")

    def test_alignment_units_generic_and_overrides(self):
        self.assertEqual(_alignment_units("12,368"), "TWELVE THOUSAND THREE HUNDRED SIXTY EIGHT".split())
        self.assertEqual(_alignment_units("33.1%"), "THIRTY THREE POINT ONE PERCENT".split())
        self.assertEqual(_alignment_units("GPT-6"), ["G", "P", "T", "SIX"])
        self.assertEqual(_alignment_units("VLMs"), ["V", "L", "M", "S"])
        self.assertEqual(_alignment_units("CustomX", overrides={"CustomX": "custom ten"}), ["CUSTOM", "TEN"])

    def test_aligner_id_preserves_ctc_onnx_format(self):
        self.assertEqual(
            aligner_id({"backend": "ctc-onnx", "model": "wav2vec2-base-960h"}),
            "wav2vec2-base-960h/ctc-viterbi-energy-v2",
        )
        self.assertEqual(
            aligner_id({"backend": "energy-proportional"}),
            "energy-v1/energy-proportional-ctc-viterbi-energy-v2",
        )

    def test_energy_proportional_english_and_chinese_roundtrip(self):
        sr, fps = 48000, 30
        pcm = _voiced_pcm(sr=sr, pre_s=0.1, voice_s=1.2, post_s=0.1)
        cfg = {"backend": "energy-proportional", "model": "energy-v1"}

        for lang, text, expected_sub in (
            ("en", "Hello world, 33.1% ready.", "Hello world, 33.1% ready."),
            ("zh", "欢迎来到示例短片。", "欢迎来到示例短片。"),
        ):
            with self.subTest(lang=lang):
                words = align(text, pcm, sr, aligner_cfg=cfg, lang=lang)
                self.assertEqual([w["word"] for w in words], display_tokens(text, lang))
                self.assertGreaterEqual(words[0]["start_s"], 0.08)
                self.assertLessEqual(words[-1]["end_s"], 1.32)
                for a, b in zip(words, words[1:]):
                    self.assertLessEqual(a["end_s"], b["start_s"] + 1e-6)
                tokens = [
                    {
                        "word": w["word"],
                        "key": w["key"],
                        "start_sec": w["start_s"],
                        "end_sec": w["end_s"],
                        "start_frame": round(w["start_s"] * fps),
                        "end_frame": max(round(w["start_s"] * fps) + 1, round(w["end_s"] * fps)),
                    }
                    for w in words
                ]
                script = {
                    "fps": fps,
                    "lang": lang,
                    "spacing_ms": {"subtitle_lead": 0, "subtitle_tail": 100},
                    "scenes": [{"id": "S0", "start_frame": 0, "duration_frames": 60, "cues": [{"id": "c0", "text": text}]}],
                }
                rows = subtitles(script, {"c0": {"tokens": tokens}})
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]["text"], expected_sub)

    def test_custom_backend_registration(self):
        self.addCleanup(ALIGNER_BACKENDS.pop, "dummy-test", None)
        self.addCleanup(TTS_BACKENDS.pop, "dummy-tts", None)
        register_aligner_backend("dummy-test", lambda text, *_a, **_kw: [{"word": text}])
        register_tts_backend("dummy-tts", lambda *_a, **_kw: None)
        self.assertEqual(align("hi", np.zeros(100, np.int16), 48000, aligner_cfg={"backend": "dummy-test"}), [{"word": "hi"}])


if __name__ == "__main__":
    unittest.main()
