#!/usr/bin/env python3
"""Align recorded or cached speech and derive one edit clock for all renderers."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.io import wavfile

from film_engine.audio.speech import align, aligner_id, synthesize  # noqa: E402
from film_engine.audio.recording import read_take  # noqa: E402
from film_engine.audio.timeline import frames_for_ms, timeline_data  # noqa: E402
from film_engine.tools.render_spec import DEFAULT_CONFIG, load_pipeline, motion_knots, resolve_events  # noqa: E402


def process_clip(
    cue, script, paths, sr, speed, *,
    pronunciations=None, alignment_overrides=None, aligner_cfg=None, tts_cfg=None,
):
    """Keep the prior take cache. Never use a first-occurrence dictionary for CTC."""
    cache, models = paths["audio_cache"], paths.get("audio_models")
    cache.mkdir(parents=True, exist_ok=True)
    text = cue["text"]
    if "recording_sha256" in cue:
        pcm = read_take(cue, paths["audio_takes"], sr)
        digest = hashlib.sha256(pcm.tobytes()).hexdigest()
        path = cache / (digest + ".wav")
    else:
        spoken = cue.get("speech_text", text)
        voice, lang = script["voice"], script.get("lang", "en-us")
        key = f"word-timed|{script['engine']}|{voice}|{lang}|{speed}|{text}|{spoken}"
        path = cache / (hashlib.sha1(key.encode()).hexdigest()[:16] + ".wav")
        if path.is_file() and wavfile.read(path, mmap=True)[0] != sr:
            path = path.with_name(f"{path.stem}.{sr}.wav")
        if not path.is_file():
            for k, v in (pronunciations or {}).items():
                spoken = spoken.replace(k, v)
            spoken = spoken.replace("—", ", ").replace("–", " ")
            synthesize(
                spoken, voice, lang, speed, path, models, sr,
                tts_cfg=tts_cfg, engine=script.get("engine"),
            )
        rate, pcm = wavfile.read(path)
        if rate != sr or pcm.dtype != np.int16 or pcm.ndim != 1 or not pcm.size:
            raise ValueError(f"Invalid cached mono take {path}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
    meta = path.with_suffix(".ctc.json")
    timing = json.loads(meta.read_text()) if meta.is_file() else {}
    expected_aligner = aligner_id(aligner_cfg)
    if (timing.get("aligner"), timing.get("waveHash"), timing.get("text")) != (expected_aligner, digest, text):
        timing = {"aligner": expected_aligner, "waveHash": digest, "text": text,
                  "words": align(text, pcm, sr, models, aligner_cfg=aligner_cfg,
                                 overrides=alignment_overrides, lang=script.get("lang", "en"))}
        meta.write_text(json.dumps(timing, indent=2, ensure_ascii=False))
    return pcm, timing


def stamp_words(raw, start, scene_start, end, fps):
    """Global seconds retain acoustic precision. Frame rounding happens only once."""
    words, first_hit = [], {}
    base = start / fps
    prev_end = 0.
    for item in raw:
        a, b = (round(base + item[k], 6) for k in ("start_s", "end_s"))
        if not prev_end <= a < b:
            raise ValueError(f"Non-monotone CTC span for {item['word']!r}: {prev_end}, {a}, {b}")
        af, bf = round(a*fps), round(b*fps)
        bf = max(af+1, bf)
        if (words and af < words[-1]["end_frame"]) or bf > end:
            raise ValueError(f"Token {item['word']!r} does not fit the narration clock")
        w = {"word": item["word"], "key": item["key"], "start_sec": a, "end_sec": b,
             "start_frame": af, "end_frame": bf, "localStart": af-scene_start,
             "localEnd": bf-scene_start, "ctc_char_score": item["ctc_char_score"],
             "ctc_start_sec": round(base+item["ctc_start_s"], 6),
             "ctc_end_sec": round(base+item["ctc_end_s"], 6)}
        if "units" in item:
            w["spoken"] = [{"word": unit["word"], "start_sec": round(base + unit["start_s"], 6),
                            "end_sec": round(base + unit["end_s"], 6),
                            "start_frame": round((base + unit["start_s"])*fps),
                            "end_frame": max(round((base + unit["start_s"])*fps)+1,
                                             round((base + unit["end_s"])*fps))}
                           for unit in item["units"]]
        words.append(w)
        first_hit.setdefault(item["key"], {"start": af, "end": bf, "localStart": af-scene_start,
                                           "localEnd": bf-scene_start})
        prev_end = b
    return words, first_hit


def build_track(
    script, paths, sr, *,
    pronunciations=None, alignment_overrides=None, aligner_cfg=None, tts_cfg=None,
):
    fps = script["fps"]
    mono = np.zeros(round(script["total_frames"] * sr / fps), dtype=np.float32)
    timeline = {}
    sample_end = 0
    for scene in script["scenes"]:
        scene_start = scene["start_frame"]
        scene_end = scene_start + scene["duration_frames"]
        prelap = scene.get("voice_preroll_frames", 0)
        if not 0 <= prelap <= scene_start:
            raise ValueError(f"Invalid voice pre-roll in {scene['id']}")
        previous = scene_start - prelap
        for i, cue in enumerate(scene["cues"]):
            key = cue["id"]
            gap = cue.get("gap_frames", frames_for_ms(script, "cue_gap"))
            start = (scene_start + cue["offset_frame"] if "offset_frame" in cue else previous + gap)
            if start < previous or key in timeline:
                raise ValueError(f"Invalid, overlapping or duplicate cue {key}")
            limit = scene_end - scene.get("voice_tail_frames", frames_for_ms(script, "scene_tail"))
            for future in scene["cues"][i+1:]:
                if "offset_frame" in future:
                    limit = min(limit, scene_start + future["offset_frame"] -
                                frames_for_ms(script, "minimum_gap"))
                    break
            offset = round(start * sr / fps)
            if offset < sample_end:
                raise ValueError(f"Recording overlap at {key}")
            speed = cue.get("speed", script["default_speed"])
            speeds = [speed] if "recording_sha256" in cue else [speed, script["retry_speed"]]
            for speed in dict.fromkeys(speeds):
                take, alignment = process_clip(
                    cue, script, paths, sr, speed,
                    pronunciations=pronunciations, alignment_overrides=alignment_overrides,
                    aligner_cfg=aligner_cfg, tts_cfg=tts_cfg,
                )
                if offset + len(take) <= round(limit * sr / fps):
                    break
            else:
                raise ValueError(f"{key}: voice overflow, need {len(take)/sr:.3f}s, "
                                 f"window {(limit-start)/fps:.3f}s at speed {speed}")
            clip = take.astype(np.float32) / 32768
            ramp = np.linspace(0., 1., min(round(.008 * sr), len(clip)//4))
            clip[:len(ramp)] *= ramp
            clip[-len(ramp):] *= ramp[::-1]
            mono[offset:offset+len(clip)] = clip
            sample_end = offset + len(take)
            end = round(sample_end * fps / sr)
            tokens, lookup = stamp_words(alignment["words"], start, scene_start, end, fps)
            timeline[key] = {"sceneId": scene["id"], "sceneStart": scene_start,
                             "start": start, "end": end, "localStart": start-scene_start,
                             "localEnd": end-scene_start, "speed": speed,
                             "takeHash": alignment["waveHash"], "tokens": tokens, "words": lookup}
            source_label = "recorded" if "recording_sha256" in cue else f"{speed:.2f}x"
            print(f"{key:20}  {start:5}–{end:<5}  {source_label}  {len(tokens)} tokens  "
                  f"{(limit-start)/fps - len(clip)/sr:.3f}s available", flush=True)
            previous = end
    return mono, timeline


def normalize_voice(mono, sr, dest):
    """One gain for the whole reading, with a peak ceiling and no time shift."""
    active = mono[np.abs(mono) > 10**(-35/20)]
    if not len(active) or not np.all(np.isfinite(mono)):
        raise ValueError("Empty or invalid voice track")
    gain = min(10**(-18/20) / np.sqrt(np.mean(active**2)), 10**(-1.5/20) / np.max(np.abs(mono)))
    pcm = np.rint(mono * gain * 32767).astype(np.int16)
    wavfile.write(dest, sr, np.column_stack((pcm, pcm)))


def generate(pipeline):
    paths = pipeline["paths"]
    script = json.loads(paths["narration"].read_text())
    sr = pipeline["audit"]["sample_rate"]
    audio_cfg = pipeline.get("audio", {})
    pronunciations = audio_cfg.get("pronunciations", script.get("pronunciations", {}))
    alignment_overrides = audio_cfg.get("alignment_overrides", script.get("alignment_overrides", {}))
    aligner_cfg = audio_cfg.get("aligner", {})
    tts_cfg = audio_cfg.get("tts", {})
    mono, voice = build_track(
        script, paths, sr,
        pronunciations=pronunciations, alignment_overrides=alignment_overrides,
        aligner_cfg=aligner_cfg, tts_cfg=tts_cfg,
    )
    data = timeline_data(script, voice)
    data["aligner"] = aligner_id(aligner_cfg)
    data["events"] = resolve_events(pipeline, data)
    data["motion"] = {s["id"]: motion_knots(s, data["events"]) for s in pipeline["scenes"]}
    build = paths["audio_build"]
    build.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=build) as folder:
        wav = Path(folder) / "voice.wav"
        normalize_voice(mono, sr, wav)
        data["voiceHash"] = hashlib.sha256(wav.read_bytes()).hexdigest()
        for output in (paths["audio_voice"], paths["audio_narration"]):
            output.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(wav, output)
        wav.replace(build / wav.name)
    intervals = [[cue["tokens"][0]["start_sec"], cue["tokens"][-1]["end_sec"]]
                 for cue in voice.values()]
    for path, payload in [(build / "voice_intervals.json", intervals),
                          (build / "cue_timeline.json", voice), (paths["timeline"], data)]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    print(f"{len(voice)} takes, {sum(len(c['tokens']) for c in voice.values())} aligned words, "
          f"{len(data['subtitles'])} phrases, {len(data['events'])} shared events.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    generate(load_pipeline(parser.parse_args().config))
