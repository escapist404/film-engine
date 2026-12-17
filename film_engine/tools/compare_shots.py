"""Build an offline A/B board from matching decoded frames of two exports."""
from __future__ import annotations

import argparse
import base64
import csv
from fractions import Fraction
import hashlib
from html import escape
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from film_engine.tools.render_spec import DEFAULT_CONFIG, load_pipeline, scale_frames, total_output_frames  # noqa: E402


def movie_info(path):
    raw = subprocess.check_output([
        'ffprobe', '-v', 'error', '-select_streams', 'v:0', '-of', 'json',
        '-show_entries', 'stream=width,height,avg_frame_rate,nb_frames', str(path)])
    data = json.loads(raw)['streams'][0]
    rate = Fraction(data['avg_frame_rate'])
    if rate.denominator != 1:
        raise ValueError('Use integer-rate CFR masters')
    return data['width'], data['height'], int(rate), int(data['nb_frames'])


def fingerprint(src):
    h = hashlib.sha256()
    with src.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def frame_images(movie, frames):
    """Use presentation order. Do not seek to approximate keyframes or resample."""
    frames = sorted(set(frames))
    select = '+'.join(f'eq(n\\,{n})' for n in frames)
    with TemporaryDirectory() as tmp:
        subprocess.run([
            'ffmpeg', '-nostdin', '-v', 'error', '-xerror', '-i', str(movie), '-an',
            '-vf', 'select=' + select, '-fps_mode', 'passthrough', '-frames:v', str(len(frames)),
            '-c:v', 'png', '-compression_level', '5', str(Path(tmp) / '%06d.png')], check=True)
        files = sorted(Path(tmp).glob('*.png'))
        if len(files) != len(frames):
            raise ValueError(f'Incomplete A/B extraction from {movie}')
        return {f: base64.b64encode(p.read_bytes()).decode() for f, p in zip(frames, files)}


def picks(names, pipeline, fps, total, *, events=None):
    timeline = json.loads(pipeline['paths']['timeline'].read_text())
    if events is None:
        events = timeline['events']
    for name in names:
        key, _, desc = name.partition('=')
        key, _, offset = key.partition('@')
        if key.isdecimal():
            frame = int(key)
        else:
            frame = scale_frames(float(events[key]['sec']) + float(offset or 0), fps, 1)
        if not 0 <= frame < total:
            raise ValueError(f'Invalid frame {frame}')
        scene = max(s['index'] for s in pipeline['scenes']
                    if scale_frames(s['start_frame'], fps, pipeline['base_fps']) <= frame)
        yield frame, scene, desc or key


def original_frames(args, cfg, take, fps, total):
    """Use the earlier edit's own chapter clock, even for same-frame comparisons."""
    script_path = args.before.with_name('narration.json')
    script = json.loads(script_path.read_text()) if script_path.is_file() else None
    if script and scale_frames(script['total_frames'], fps, script['fps']) != total:
        raise ValueError(f'Wrong caption clock at {script_path}')
    if getattr(args, 'match_events', False):
        table = args.before.with_suffix('.events.csv')
        if not script:
            raise ValueError(f'Event comparisons need {script_path}')
        with table.open(encoding='utf-8-sig', newline='') as source:
            events = {row['event']: row for row in csv.DictReader(source)}
        cells = list(picks(args.picks, cfg, fps, total, events=events))
    else:
        cells = take
    for frame, act, _ in cells:
        if script:
            act = max(i for i, scene in enumerate(script['scenes'])
                      if scale_frames(scene['start_frame'], fps, script['fps']) <= frame)
        yield frame, act


STYLE = """
*{box-sizing:border-box}body{margin:0;background:#0c1116;color:#eff5f6;font:16px/1.55 system-ui,sans-serif}
main{max-width:1770px;padding:30px 24px 60px;margin:auto}small,footer,code{color:#a2b4c4}
h1{font-size:clamp(24px,3vw,36px);line-height:1.25;margin:.45em 0 .3em;letter-spacing:-.03em}
h2{font-size:18px;font-weight:550;margin:0 0 14px}
h2 code{font-size:14px;color:#8edbc9;font-weight:500;display:inline-block;margin-right:20px}
header{padding-bottom:15px}section{border-top:1px solid #273642;padding:24px 0 27px}
div{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}
figure{margin:0}figcaption{font-weight:550;font-size:14px;padding-bottom:7px;color:#afbfca}
figure+figure figcaption{color:#94dfcf}img{width:100%;height:auto;display:block}
a{display:block}a:focus-visible{outline:2px solid #8edbc9}footer{overflow-wrap:anywhere;font-size:13px}
@media(max-width:760px){main{padding:20px 12px}div{grid-template-columns:1fr}h2 code{display:block}}
"""


def board(args):
    cfg = load_pipeline(args.config)
    spec = movie_info(args.before)
    width, height, fps, total = spec
    if spec != movie_info(args.after) or total != total_output_frames(cfg, fps):
        raise ValueError('Both exports must have the same timebase, duration and image dimensions')
    take = list(picks(args.picks, cfg, fps, total))
    frames = [x[0] for x in take]
    old = list(original_frames(args, cfg, take, fps, total))
    left = frame_images(args.before, [f for f, _ in old])
    right = frame_images(args.after, frames)
    mode = ('按两版各自的事件表定位，保留相同的动作与相对时间' if getattr(args, 'match_events', False)
            else '使用从零起算的相同全局帧号')
    title = escape(args.title)
    html = [
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        f'<title>{title}</title><style>{STYLE}</style><main><header>',
        f'<small>{escape(cfg["brand"])}　 /　{width} × {height}　 /　{fps} fps</small><h1>{title}</h1>',
        f'<p>两版均直接取自成片，{mode}，保留完整构图、字幕与原始尺寸。标题按新版标注，时间码末两位为帧。</p></header>']
    for (frame, scene, desc), (before, earlier) in zip(take, old):
        sec, f = divmod(frame, fps)
        tc = f'{sec//60:02}:{sec%60:02}:{f:02}'
        info = f'Act {scene}　 F{frame}　 {tc}'
        html.append(f'<section><h2><code>{info}</code>{escape(desc)}</h2><div>')
        for label, src, at, act in (('原版 · '+args.old_label, left, before, earlier),
                                    ('新版 · '+args.new_label, right, frame, scene)):
            caption = escape(label)
            if (before, earlier) != (frame, scene):
                caption += f'　Act {act}　F{at}'
            html.append(f'<figure><figcaption>{caption}</figcaption>'
                        f'<img loading="lazy" width="{width}" height="{height}" '
                        f'alt="Act {act} F{at} {caption}" src="data:image/png;base64,{src[at]}"></figure>')
        html.append('</div></section>')
    html.append('<footer>SHA-256<br>')
    for label, src in [('原版', args.before), ('新版', args.after)]:
        html.append(f'{label}　<code>{fingerprint(src)}</code><br>')
    html.append('</footer></main></html>')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text('\n'.join(html), encoding='utf-8')
    print(args.output, frames)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--before', required=True, type=Path)
    parser.add_argument('--after', required=True, type=Path)
    parser.add_argument('--old-label', required=True)
    parser.add_argument('--new-label', required=True)
    parser.add_argument('--match-events', action='store_true',
                        help='Use the earlier movie’s .events.csv to compare matching moments')
    parser.add_argument('--title', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('picks', nargs='+', help='event[ @seconds]=description or output_frame=description')
    board(parser.parse_args())
