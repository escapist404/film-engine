"""Assemble existing recordings at their original pitch and speed.

All splice coordinates refer to the unmodified mono file. Only quiet
room tone may be removed or extended. Re-align the resulting PCM instead
of guessing word boundaries in the added pauses.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from scipy.io import wavfile


def read_take(cue: dict, directory: Path, sample_rate: int):
    key = cue["id"]
    if not key or Path(key).name != key:
        raise ValueError(f"Invalid recording id {key!r}")
    path = directory / (key + ".wav")
    if hashlib.sha256(path.read_bytes()).hexdigest() != cue["recording_sha256"]:
        raise ValueError(f"Recording changed for {key}")
    sr, source = wavfile.read(path)
    if sr != sample_rate or source.ndim != 1 or source.dtype != np.int16 or not source.size:
        raise ValueError(f"Invalid recording for {key}")
    edits = cue.get("silence_edits", ())
    if not edits:
        return source
    chunks = []
    cursor = 0
    pad = round(.008 * sr)
    for edit in edits:
        at = edit["at_sample"]
        remove = edit.get("remove_samples", 0)
        wait = edit.get("add_samples", 0)
        if any(type(n) is not int for n in (at, remove, wait)):
            raise ValueError(f"Pause edits need whole samples for {key}")
        stop = at + remove
        if (not 0 <= cursor <= at <= stop <= len(source) or wait < 0
                or (stop == at) == (wait == 0)):
            raise ValueError(f"Bad pause edit for {key}")
        # A transcription boundary alone is insufficient. Reject splices
        # through an audible phoneme, including on either side of the cut.
        pcm = source[max(0, at-pad):stop+pad].astype(np.float64) / 32768.
        if not len(pcm) or np.sqrt(np.mean(pcm**2)) > 10**(-45/20) or np.max(abs(pcm)) > 10**(-32/20):
            raise ValueError(f"Non-silent edit for {key} at sample {at}")
        chunks.append(source[cursor:at])
        if wait:
            chunks.append(np.zeros(wait, np.int16))
        cursor = stop
    chunks.append(source[cursor:])
    output = np.concatenate(chunks)
    if not output.size:
        raise ValueError(f"Empty recording after edits in {key}")
    return output
