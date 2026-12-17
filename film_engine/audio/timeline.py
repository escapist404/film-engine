"""Rendering-safe timeline helpers. No TTS, model or DSP imports."""
from __future__ import annotations

import hashlib
import json
import re


def script_hash(script):
    canonical = json.dumps(script, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def frames_for_ms(script, key):
    return round(script.get("spacing_ms", {}).get(key, 0) * script["fps"] / 1000)


def _phrase_ranges(cue, tokens):
    """Resolve one or more semantic caption cuts, including repeated words."""
    requested = cue.get("subtitle_break_before", [])
    if not isinstance(requested, list):
        requested = [requested]
    cuts = [0]
    for split in requested:
        word = split["word"] if isinstance(split, dict) else split
        key = re.sub("[^a-z0-9]", "", word.lower())
        hits = [i for i, token in enumerate(tokens) if token["key"] == key]
        nth = split.get("occurrence") if isinstance(split, dict) else None
        if (nth is None and len(hits) != 1) or (nth is not None and not 1 <= nth <= len(hits)):
            raise ValueError(f"{cue['id']}: ambiguous or absent subtitle boundary {split!r}")
        pos = hits[(nth or 1) - 1]
        if pos <= cuts[-1]:
            raise ValueError(f"{cue['id']}: unordered subtitle boundary {split!r}")
        cuts.append(pos)
    return zip(cuts, cuts[1:] + [len(tokens)])


def subtitles(script, voice):
    """Caption rows have inclusive ends. Their ordered word spans are half-open."""
    result = []
    lead, tail = (frames_for_ms(script, k) for k in ("subtitle_lead", "subtitle_tail"))
    for scene in script["scenes"]:
        previous = None
        for cue in scene["cues"]:
            key = cue["id"]
            group = cue.get("subtitle", key)
            if group is not None:
                span = voice[key]
                tokens = span["tokens"]
                if [w["word"] for w in tokens] != cue["text"].split():
                    raise ValueError(f"{key}: display words differ from the aligned take")
                for i, (a, b) in enumerate(_phrase_ranges(cue, tokens)):
                    fields = ("word", "key", "start_sec", "end_sec", "start_frame", "end_frame")
                    parts = [{k: w[k] for k in fields} for w in tokens[a:b]]
                    text = " ".join(w["word"] for w in parts)
                    start = max(scene["start_frame"] - scene.get("voice_preroll_frames", 0),
                                parts[0]["start_frame"] - (lead if not i else 0))
                    finish = min(scene["start_frame"] + scene["duration_frames"] - 1,
                                 parts[-1]["end_frame"] - 1 + tail)
                    if not i and group == previous:
                        row = result[-1]
                        row["text"] += ("" if row["text"].endswith("—") else " ") + text
                        row["tokens"].extend(parts)
                        row["endFrame"] = finish
                    else:
                        result.append({"id": group if not i else f"{group}.{i+1}", "cueId": key,
                                       "startFrame": start, "endFrame": finish,
                                       "text": text, "tokens": parts})
            previous = group
    for current, following in zip(result, result[1:]):
        current["endFrame"] = min(current["endFrame"], following["startFrame"] - 1)
        if current["endFrame"] < current["tokens"][-1]["end_frame"] - 1:
            raise ValueError(f"Caption truncates speech in {current['id']}")
    if len({s["id"] for s in result}) != len(result):
        raise ValueError("Duplicate subtitle rows")
    return result


def timeline_data(script, voice):
    return {"schemaVersion": 2, "scriptHash": script_hash(script), "fps": script["fps"],
            "voice": voice, "subtitles": subtitles(script, voice)}
