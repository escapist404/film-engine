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

# A changed decoder or acoustic boundary rule invalidates timings, not the takes.
ALIGNER_VERSION = "ctc-viterbi-energy-v2"
CTC_SR = 16000
CTC_STEP = 320 / CTC_SR

TTS_BACKENDS: dict[str, Callable] = {}


def register_tts_backend(name: str, fn: Callable) -> None:
    """Register a pluggable TTS backend handler."""
    TTS_BACKENDS[name] = fn


def aligner_id(aligner_cfg: dict | None = None) -> str:
    """Build the cache-key aligner identifier from the project's aligner config."""
    model = (aligner_cfg or {}).get("model")
    if not model:
        raise ValueError("Missing audio.aligner.model in pipeline spec")
    return f"{model}/{ALIGNER_VERSION}"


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


def align(text, pcm, sr, models, *, aligner_cfg=None, overrides=None):
    """Force-align the actual stored PCM. Return ordered tokens, even for repeats."""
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
    for token in text.split():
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
        row = dict(word=token, key=re.sub("[^a-z0-9]", "", token.lower()),
                   start_s=start, end_s=end, ctc_start_s=start, ctc_end_s=end,
                   ctc_char_score=round(float(np.mean(scores)), 4))
        if len(spoken) > 1:
            row["units"] = spoken
        result.append(row)
    return _refine_edges(result, x, sr)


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
