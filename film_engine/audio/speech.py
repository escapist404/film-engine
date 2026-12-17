"""Configurable offline speech alignment and pluggable TTS synthesis."""
from __future__ import annotations

import json
import re
from functools import lru_cache
from math import gcd
from typing import Callable

import numpy as np
import onnxruntime as ort
from num2words import num2words
from scipy.io import wavfile
from scipy.signal import resample_poly
from scipy.special import softmax

from film_engine.audio.timeline import display_tokens, is_cjk, token_key

# A changed decoder or acoustic boundary rule invalidates timings, not the takes.
ALIGNER_VERSION = "ctc-viterbi-energy-v2"
CTC_SR = 16000
CTC_STEP = 320 / CTC_SR

TTS_BACKENDS: dict[str, Callable] = {}
ALIGNER_BACKENDS: dict[str, Callable] = {}


def register_tts_backend(name: str, fn: Callable) -> None:
    """Register a pluggable TTS backend handler."""
    TTS_BACKENDS[name] = fn


def register_aligner_backend(name: str, fn: Callable) -> None:
    """Register a pluggable speech alignment backend handler."""
    ALIGNER_BACKENDS[name] = fn


def aligner_id(aligner_cfg: dict | None = None) -> str:
    """Build the cache-key aligner identifier from the project's aligner config."""
    cfg = aligner_cfg or {}
    backend = cfg.get("backend", "ctc-onnx")
    model = cfg.get("model")
    if not model:
        if backend == "energy-proportional":
            model = "energy-v1"
        elif backend == "whisper":
            model = "whisper"
        else:
            raise ValueError("Missing audio.aligner.model in pipeline spec")
    if backend == "ctc-onnx":
        return f"{model}/{ALIGNER_VERSION}"
    return f"{model}/{backend}-{ALIGNER_VERSION}"


@lru_cache(maxsize=2)
def _load_supertonic(directory, model_name: str):
    from supertonic import TTS
    return TTS(model=model_name, model_dir=directory / model_name,
               auto_download=False, intra_op_num_threads=4, inter_op_num_threads=1)


@lru_cache(maxsize=4)
def _recognizer(directory, model_name: str, onnx_rel: str, vocab_rel: str):
    folder = directory / model_name
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    recognizer = ort.InferenceSession(str(folder / onnx_rel), opts,
                                      providers=["CPUExecutionProvider"])
    return recognizer, json.loads((folder / vocab_rel).read_text())


def _ctc_path(logits, labels, blank):
    """Viterbi path with a mandatory blank between identical adjacent labels."""
    states = np.full(2 * len(labels) + 1, blank)
    states[1::2] = labels
    skip = np.zeros(len(states), dtype=bool)
    skip[2:] = (states[2:] != blank) & (states[2:] != states[:-2])
    scores = np.full(len(states), -np.inf)
    scores[0] = 0.
    moves = np.zeros((len(logits), len(states)), dtype=np.int8)
    for frame, row in enumerate(logits):
        advance = np.r_[-np.inf, scores[:-1]]
        jump = np.where(skip, np.r_[-np.inf, -np.inf, scores[:-2]], -np.inf)
        candidates = np.stack([scores, advance, jump])
        moves[frame] = candidates.argmax(axis=0)
        # Subtracting logsumexp(row) would change every path by the same amount.
        scores = candidates.max(axis=0) + row[states]
    end = len(states) - 2 + int(scores[-1] > scores[-2])
    if not np.isfinite(scores[end]):
        raise ValueError("Speech is too short to align the complete transcript")
    path = np.empty(len(logits), dtype=int)
    for frame in reversed(range(len(logits))):
        path[frame] = end
        end -= int(moves[frame, end])
    return path


def _expand_numbers(text):
    def expand(match):
        words = num2words(match[1].replace(",", "")).replace(" and ", " ")
        return words + (" percent" if match[2] else "")

    return re.sub(r"(?<![\w-])(\d+(?:,\d{3})*(?:\.\d+)?)(%?)(?!\w)", expand, text)


def _alignment_units(word, overrides=None):
    # One typographic token can contain several distinct spoken words.
    text = word.strip(",.!?;:").replace("’", "'")
    if overrides and text in overrides:
        text = overrides[text]
    else:
        text = re.sub(r"\b([A-Z]{2,})-(\d+)\b", lambda m: " ".join(m.group(1)) + " " + m.group(2), text)
        text = re.sub(r"\b([A-Z]{2,})s\b", lambda m: " ".join(m.group(1)) + " s", text)
    units = re.findall(r"[A-Z]+(?:'[A-Z]+)*", _expand_numbers(text).upper())
    if not units:
        raise ValueError(f"Missing English alignment spelling for {word!r}")
    return units


def _refine_edges(words, x, sr):
    """Redistribute short CTC blanks at local RMS valleys. Preserve real pauses.

    CTC emits character peaks, which can omit unvoiced consonants. Only use
    energy between consecutive labelled runs. This cannot swap words or force
    silence into a long trailing token.
    """
    hop = max(1, round(.005 * sr))
    energy = np.sqrt(np.mean(x[:len(x)//hop*hop].reshape(-1, hop)**2, axis=1))
    time = np.arange(len(energy)) * hop / sr
    voiced = energy > 10**(-46 / 20)
    if not np.any(voiced):
        raise ValueError("No acoustic energy in the aligned take")
    words[0]["start_s"] = max(0., words[0]["ctc_start_s"] - .08,
                              min(words[0]["ctc_start_s"], float(time[voiced][0])))
    words[-1]["end_s"] = min(len(x) / sr, words[-1]["ctc_end_s"] + .18,
                             max(words[-1]["ctc_end_s"], float(time[voiced][-1] + hop / sr)))
    for prev, nxt in zip(words, words[1:]):
        lo, hi = prev["ctc_end_s"], nxt["ctc_start_s"]
        if hi <= lo:
            continue
        gap = np.flatnonzero((time >= lo) & (time < hi))
        if not len(gap):
            continue
        if hi - lo < .125:
            # At most 60 ms of pre-roll on initial fricatives.
            near = gap[time[gap] >= hi - .06]
            if len(near):
                centre = (lo + hi) / 2
                cost = energy[near] + .018 * np.abs(time[near] - centre) / (hi - lo)
                split = float(time[near[np.argmin(cost)]])
                prev["end_s"] = nxt["start_s"] = split
        else:
            # Deactivate the subtitle highlight during a genuine breath.
            silent = gap[~voiced[gap]]
            if len(silent):
                prev["end_s"] = min(lo + .07, float(time[silent[0]]))
                nxt["start_s"] = max(hi - .06, min(hi, float(time[silent[-1]] + hop / sr)))
    return words


def _ctc_onnx_align(text, pcm, sr, models, *, aligner_cfg=None, overrides=None, lang="en"):
    """Force-align English PCM using a CTC ONNX acoustic model + energy edge refinement."""
    cfg = aligner_cfg or {}
    model_name = cfg.get("model")
    if not model_name:
        raise ValueError("Missing audio.aligner.model in pipeline spec")
    recognizer, vocab = _recognizer(
        models,
        model_name,
        cfg.get("onnx", "onnx/model_quantized.onnx"),
        cfg.get("vocab", "vocab.json"),
    )
    x = pcm.astype(np.float64) / 32768
    divisor = gcd(sr, CTC_SR)
    signal = resample_poly(x, CTC_SR // divisor, sr // divisor).astype(np.float32)
    signal = (signal - signal.mean()) / np.sqrt(signal.var() + 1e-7)
    logits = recognizer.run(None, {"input_values": signal[None, :]})[0][0]
    labels, ranges = [], []
    for token in display_tokens(text, lang):
        units = []
        for unit in _alignment_units(token, overrides=overrides):
            if labels:
                labels.append(vocab["|"])
            first = len(labels)
            labels.extend(vocab[char] for char in unit)
            units.append((unit, first, len(labels) - 1))
        ranges.append((token, units))
    path = _ctc_path(logits, labels, vocab["<pad>"])
    probs = softmax(logits, axis=1)
    result = []
    for token, units in ranges:
        spoken, scores = [], []
        for unit, first, last in units:
            hits = np.flatnonzero((path >= 2 * first + 1) & (path <= 2 * last + 1))
            for i in range(first, last + 1):
                scores.append(probs[path == 2*i + 1, labels[i]].max())
            spoken.append(dict(word=unit.lower(), start_s=float(hits[0])*CTC_STEP,
                               end_s=min(len(x)/sr, (float(hits[-1])+1)*CTC_STEP)))
        start, end = spoken[0]["start_s"], spoken[-1]["end_s"]
        row = dict(word=token, key=token_key(token, lang),
                   start_s=start, end_s=end, ctc_start_s=start, ctc_end_s=end,
                   ctc_char_score=round(float(np.mean(scores)), 4))
        if len(spoken) > 1:
            row["units"] = spoken
        result.append(row)
    return _refine_edges(result, x, sr)


def _ctc_zh_onnx_align(text, pcm, sr, models, *, aligner_cfg=None, overrides=None, lang="zh"):
    """Character-level CTC ONNX alignment for Chinese/CJK + embedded Latin tokens."""
    cfg = aligner_cfg or {}
    model_name = cfg.get("model")
    if not model_name:
        raise ValueError("Missing audio.aligner.model for ctc-zh-onnx")
    recognizer, vocab = _recognizer(
        models,
        model_name,
        cfg.get("onnx", "onnx/model_quantized.onnx"),
        cfg.get("vocab", "vocab.json"),
    )
    blank = vocab.get("<pad>", vocab.get("<blk>", 0))
    space_tok = vocab.get("|", vocab.get(" "))
    x = pcm.astype(np.float64) / 32768
    divisor = gcd(sr, CTC_SR)
    signal = resample_poly(x, CTC_SR // divisor, sr // divisor).astype(np.float32)
    signal = (signal - signal.mean()) / np.sqrt(signal.var() + 1e-7)
    logits = recognizer.run(None, {"input_values": signal[None, :]})[0][0]
    labels, spans = [], []
    for token in display_tokens(text, lang):
        key = token_key(token, lang)
        chars = [c for c in ((overrides or {}).get(token, key) or key) if c in vocab]
        if not chars:
            chars = [c for c in token.upper() if c in vocab]
        if not chars:
            raise ValueError(f"Token {token!r} has no characters in CTC vocabulary")
        if labels and space_tok is not None:
            labels.append(space_tok)
        first = len(labels)
        labels.extend(vocab[c] for c in chars)
        spans.append((token, key, first, len(labels) - 1))
    path = _ctc_path(logits, labels, blank)
    probs = softmax(logits, axis=1)
    result = []
    for token, key, first, last in spans:
        hits = np.flatnonzero((path >= 2 * first + 1) & (path <= 2 * last + 1))
        scores = [probs[path == 2 * i + 1, labels[i]].max() for i in range(first, last + 1)]
        start_s = float(hits[0]) * CTC_STEP
        end_s = min(len(x) / sr, (float(hits[-1]) + 1) * CTC_STEP)
        result.append(dict(
            word=token, key=key, start_s=start_s, end_s=end_s,
            ctc_start_s=start_s, ctc_end_s=end_s,
            ctc_char_score=round(float(np.mean(scores)), 4),
        ))
    return _refine_edges(result, x, sr)


def _whisper_align(text, pcm, sr, models, *, aligner_cfg=None, overrides=None, lang="en"):
    """Lazy Whisper word-timestamp alignment via faster-whisper or whisperx."""
    try:
        from faster_whisper import WhisperModel  # type: ignore
    except ImportError as exc:
        raise RuntimeError("whisper aligner backend requires 'faster-whisper' to be installed") from exc
    cfg = aligner_cfg or {}
    model_name = cfg.get("model", "base")
    model = WhisperModel(str(models / model_name) if (models and (models / model_name).exists()) else model_name)
    x = pcm.astype(np.float32) / 32768.0
    divisor = gcd(sr, CTC_SR)
    audio_16k = resample_poly(x, CTC_SR // divisor, sr // divisor).astype(np.float32)
    segments, _ = model.transcribe(audio_16k, language=lang.split("-")[0], word_timestamps=True)
    raw_words = [w for seg in segments for w in (seg.words or [])]
    tokens = display_tokens(text, lang)
    if not raw_words or len(raw_words) != len(tokens):
        return _energy_proportional_align(text, pcm, sr, models, aligner_cfg=cfg, overrides=overrides, lang=lang)
    result = []
    for tok, rw in zip(tokens, raw_words):
        a, b = float(rw.start), min(len(x) / sr, max(float(rw.end), float(rw.start) + 0.002))
        result.append(dict(
            word=tok, key=token_key(tok, lang), start_s=a, end_s=b,
            ctc_start_s=a, ctc_end_s=b, ctc_char_score=round(float(getattr(rw, "probability", 1.0)), 4),
        ))
    return _refine_edges(result, pcm.astype(np.float64) / 32768.0, sr)


def _energy_proportional_align(text, pcm, sr, models, *, aligner_cfg=None, overrides=None, lang="en"):
    """Zero-model acoustic aligner mapping voiced energy span proportionally across tokens."""
    tokens = display_tokens(text, lang)
    if not tokens:
        raise ValueError("Cannot align empty transcript")
    x = pcm.astype(np.float64) / 32768.0
    total_s = len(x) / sr
    hop = max(1, round(0.005 * sr))
    trimmed = x[: len(x) // hop * hop]
    if len(trimmed):
        energy = np.sqrt(np.mean(trimmed.reshape(-1, hop) ** 2, axis=1))
        times = np.arange(len(energy)) * hop / sr
        voiced = energy > 10 ** (-46 / 20)
    else:
        voiced = np.array([], dtype=bool)
    if np.any(voiced):
        v_start = float(times[voiced][0])
        v_end = min(total_s, float(times[voiced][-1] + hop / sr))
    else:
        v_start, v_end = 0.0, total_s
    if v_end <= v_start:
        v_start, v_end = 0.0, total_s

    weights: list[float] = []
    cjk = is_cjk(lang)
    for tok in tokens:
        if cjk:
            k = token_key(tok, lang)
            weights.append(float(max(1, len(k) or len(tok))))
        else:
            try:
                weights.append(float(max(1, sum(len(u) for u in _alignment_units(tok, overrides=overrides)))))
            except ValueError:
                weights.append(float(max(1, len(tok))))
    total_w = sum(weights)
    span = max(0.002 * len(tokens), v_end - v_start)
    v_end = min(total_s, v_start + span)
    v_start = max(0.0, v_end - span)

    cursor = v_start
    result = []
    for idx, (tok, w) in enumerate(zip(tokens, weights)):
        dur = (v_end - v_start) * (w / total_w)
        end_s = v_end if idx == len(tokens) - 1 else min(v_end, cursor + dur)
        end_s = max(cursor + 1e-4, end_s)
        result.append(dict(
            word=tok,
            key=token_key(tok, lang),
            start_s=round(cursor, 6),
            end_s=round(end_s, 6),
            ctc_start_s=round(cursor, 6),
            ctc_end_s=round(end_s, 6),
            ctc_char_score=1.0,
        ))
        cursor = end_s
    return result


register_aligner_backend("ctc-onnx", _ctc_onnx_align)
register_aligner_backend("ctc-zh-onnx", _ctc_zh_onnx_align)
register_aligner_backend("whisper", _whisper_align)
register_aligner_backend("energy-proportional", _energy_proportional_align)


def align(text, pcm, sr, models=None, *, aligner_cfg=None, overrides=None, lang="en"):
    """Dispatch word/character forced alignment to the configured backend."""
    backend = (aligner_cfg or {}).get("backend", "ctc-onnx")
    if backend not in ALIGNER_BACKENDS:
        raise ValueError(f"Unsupported or unregistered aligner backend {backend!r}")
    return ALIGNER_BACKENDS[backend](
        text, pcm, sr, models, aligner_cfg=aligner_cfg, overrides=overrides, lang=lang
    )


def _supertonic_synthesize(spoken, voice, lang, speed, dest, models, sr, tts_cfg):
    model_name = (tts_cfg or {}).get("model") or (tts_cfg or {}).get("engine")
    if not model_name:
        raise ValueError("Missing audio.tts.model in pipeline spec")
    tts = _load_supertonic(models, model_name)
    np.random.seed(int((tts_cfg or {}).get("seed", 47)))
    wave, duration = tts.synthesize(_expand_numbers(spoken), tts.get_voice_style(voice),
                                    total_steps=int((tts_cfg or {}).get("steps", 8)), speed=speed, lang=lang)
    native = wave[0, :int(duration.item() * tts.sample_rate)]
    active = np.flatnonzero(np.abs(native) > .001)
    if not len(active):
        raise ValueError(f"Empty speech for {spoken!r}")
    start = max(0, active[0] - round(.02 * tts.sample_rate))
    end = active[-1] + round(.04 * tts.sample_rate) + 1
    d = gcd(sr, tts.sample_rate)
    samples = resample_poly(native[start:end].astype(np.float64), sr//d, tts.sample_rate//d)
    if not np.all(np.isfinite(samples)):
        raise ValueError("Unexpected Supertonic waveform")
    voiced = samples[np.abs(samples) > .012]
    if not voiced.size:
        raise ValueError(f"No voiced samples above the level threshold for {spoken!r}")
    gain = min(.105 / np.sqrt(np.mean(voiced ** 2)), .85 / np.max(np.abs(samples)))
    wavfile.write(str(dest), sr, np.rint(samples * gain * 32767).astype(np.int16))


register_tts_backend("supertonic", _supertonic_synthesize)


def synthesize(spoken, voice, lang, speed, dest, models, sr, *, tts_cfg=None, engine=None):
    cfg = dict(tts_cfg or {})
    if engine and "engine" not in cfg:
        cfg["engine"] = engine
    backend = cfg.get("backend") or engine
    if backend not in TTS_BACKENDS:
        raise ValueError(f"Unsupported or unregistered TTS backend {backend!r}")
    TTS_BACKENDS[backend](spoken, voice, lang, speed, dest, models, sr, cfg)
