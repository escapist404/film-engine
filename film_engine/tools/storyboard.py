"""Write bilingual shot and narration documents from the verified cut."""
from __future__ import annotations

import argparse
import json
from math import ceil
import os
from pathlib import Path
import sys

from film_engine.tools.render_spec import DEFAULT_CONFIG, load_pipeline, resolve_events  # noqa: E402
from film_engine.audio.timeline import script_hash  # noqa: E402


def tc(frame, fps):
    # The first picture on or after a subframe cue is what a reader can seek.
    # The machine-readable timeline keeps the original sample-accurate value.
    seconds, frames = divmod(ceil(frame), fps)
    return f"{seconds // 60:02}:{seconds % 60:02}:{frames:02}"


def documents(pipeline):
    paths = pipeline["paths"]
    script, data, notes = [json.loads(paths[key].read_text(encoding="utf-8"))
                           for key in ("narration", "timeline", "shot_notes")]
    if script_hash(script) != data["scriptHash"] or data["events"] != resolve_events(pipeline, data):
        raise ValueError("Stale narration or edit. Run the audio build first.")
    fps, count = script["fps"], script["total_frames"]
    brand = pipeline["brand"]
    timeline_link = os.path.relpath(paths["timeline"], paths["storyboard"].parent).replace(os.sep, "/")
    english = [f"# {brand} · Teaser storyboard", "",
               f"{count/fps:.2f} seconds · {count:,} frames at {fps} fps · Blender Cycles and Remotion", "",
               "Shot times mark the first relevant action or label. Voice intervals include take handles. "
               f"They use the narration clock and an exclusive end. The [word timeline]({timeline_link}) "
               "also records acoustic onsets, caption groups and sound events.", ""]
    chinese = [f"# {brand} · 预告片分镜", "",
               f"全片 {count/fps:.2f} 秒，基准时钟 {fps} fps，共 {count:,} 帧。", "",
               "动作表标出关键动作或信息出现的时间。旁白表采用音频片段的起止时间，含短暂首尾留白，终点帧不计入片段。"
               f"实际发音边界、字幕意群和音效锚点保存在[词级时间轴]({timeline_link})。", ""]
    lines = [f"# {brand} · Narration / 中英旁白", "",
             "English voiceover with a Chinese reading translation. "
             "The final column gives silence until the next take in this act.", ""]
    for scene in pipeline["scenes"]:
        i, key = scene["index"], scene["id"]
        item = notes[key]
        begin = scene["start_frame"]
        finish = begin + scene["duration_frames"]
        span = f"{tc(begin, fps)}–{tc(finish, fps)}"
        source = (paths["anim_dir"] / "src/scenes" / f"{scene['component']}.tsx").relative_to(pipeline["root"]).as_posix()
        plate = (paths["plates_dir"]/scene["plate"]).relative_to(pipeline["root"]).as_posix()
        en, zh = item["title"]
        lines.extend([f"## {i} · {en} / {zh} · {span}", "",
                      "| Take | English | 中文 | Pause |", "| --- | --- | --- | ---: |"])
        for j, dest in enumerate((english, chinese)):
            dest.extend([f"## {i} {item['title'][j]} {span}", "",
                         f"[{scene['component']}](../{source}) · `{plate}` · `[{begin}, {finish})`", "",
                         "| 时间 | 事件 | 画面与声音 |" if j else "| Time | Event | Picture and sound |",
                         "| --- | --- | --- |"])
        previous = -1
        for name, shot, zh_shot in item["shots"]:
            marker = f"a{i}.{name}"
            f = data["events"][marker]["frame"]
            if not previous <= f < finish:
                raise ValueError(f"Shot order error at {marker}")
            for dest, desc in [(english, shot), (chinese, zh_shot)]:
                dest.append(f"| {tc(f, fps)} | `{marker}` | {desc} |")
            previous = f
        english.extend(["", "| Narration time | English |", "| --- | --- |"])
        chinese.extend(["", "| 旁白时间 | 中文译文 | 英文原句 |", "| --- | --- | --- |"])
        cues = scene["cues"]
        if set(item["zh"]) != {c["id"] for c in cues}:
            raise ValueError(f"{key} translation keys differ from the spoken takes")
        for k, cue in enumerate(cues):
            take = cue["id"]
            voice = data["voice"][take]
            a, b = voice["start"], voice["end"]
            when = f"{tc(a, fps)}–{tc(b, fps)}"
            en_text, zh_text = cue["text"].replace("|", r"\|"), item["zh"][take]
            english.append(f"| {when} | {en_text} |")
            chinese.append(f"| {when} | {zh_text} | {en_text} |")
            gap = (data["voice"][cues[k+1]["id"]]["tokens"][0]["start_sec"] -
                   voice["tokens"][-1]["end_sec"]) if k+1 < len(cues) else None
            pause = "—" if gap is None else f"{gap:.2f} s"
            lines.append(f"| `{take}` | {en_text} | {zh_text} | {pause} |")
        for rows in [english, chinese, lines]:
            rows.append("")
    return {paths[k]: "\n".join(rows) for k, rows in (
        ("storyboard", english), ("storyboard_zh", chinese), ("voice_doc", lines)) if k in paths}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    project = load_pipeline(args.config)
    for path, body in documents(project).items():
        if args.check:
            if not path.is_file() or path.read_text(encoding="utf-8") != body:
                sys.exit(f"Out of date: {path}. Run film-engine storyboard")
        else:
            path.write_text(body, encoding="utf-8")
        print(path.relative_to(project["root"]))


if __name__ == "__main__":
    main()
