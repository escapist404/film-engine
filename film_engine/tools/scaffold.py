#!/usr/bin/env python3
"""Scaffold a self-contained 5-layer Film-as-Code project wired to film-engine."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import wave

import numpy as np
from scipy.io import wavfile

import film_engine
from film_engine.audio.generate_voice import generate as generate_voice
from film_engine.audio.timeline import display_tokens, token_key
from film_engine.tools.assets import load_manifest, pin_manifest
from film_engine.tools.render_spec import load_pipeline
from film_engine.tools.storyboard import documents as build_storyboard_docs

_STARTER_COPY = {
    "en": [
        ("Opening", "Opening title", "Open on title and main theme.", "Welcome to the film."),
        ("Main", "Main sequence", "Introduce the core system demonstration.", "Here we show the complete workflow."),
        ("Closing", "Closing summary", "Summarize results and close.", "Thank you for watching."),
    ],
    "zh": [
        ("Opening", "开场片头", "展示片名与主题画面。", "欢迎来到示例短片。"),
        ("Main", "核心演示", "呈现核心流程与效果。", "这里展示完整的工作流。"),
        ("Closing", "总结收尾", "总结成果并收尾。", "感谢观看本片。"),
    ],
}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_voiced_take(path: Path, sr: int = 48000, dur_s: float = 1.2, freq: float = 220.0) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    n_pad = round(0.1 * sr)
    n_tone = round((dur_s - 0.2) * sr)
    t = np.arange(n_tone) / sr
    tone = (0.25 * np.sin(2.0 * math.pi * freq * t) * 32767).astype(np.int16)
    pcm = np.concatenate([np.zeros(n_pad, np.int16), tone, np.zeros(n_pad, np.int16)])
    wavfile.write(str(path), sr, pcm)
    return _sha256_bytes(path.read_bytes())


def _write_stereo_bed(path: Path, frames: int, sr: int = 48000) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(2)
        handle.setsampwidth(2)
        handle.setframerate(sr)
        handle.writeframes(b"\x00" * (frames * 4))
    return _sha256_bytes(path.read_bytes())


def scaffold_project(
    target_dir: Path,
    *,
    name: str | None = None,
    brand: str | None = None,
    lang: str = "en",
    fps: int = 30,
    width: int = 1920,
    height: int = 1080,
    acts: int = 2,
    init_git: bool = False,
) -> Path:
    """Create a complete 5-layer starter project and build its initial timeline & storyboard."""
    if acts < 1:
        raise ValueError("acts must be >= 1")
    root = Path(target_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)

    proj_name = re.sub(r"[^A-Za-z0-9_-]+", "_", name or root.name).strip("_-") or "FilmProject"
    proj_brand = brand or proj_name.split("_")[0].upper()
    sr = 48000
    act_frames = 3 * fps
    total_frames = acts * act_frames
    samples_per_frame = sr // fps

    for rel in (
        "spec",
        "sources/3d",
        "sources/motion",
        "sources/audio/takes",
        "sources/audio/stems",
        "sources/media",
        "scenes/blender",
        "scenes/anim/src/scenes",
        "scenes/anim/public",
        "tests",
        "docs",
    ):
        (root / rel).mkdir(parents=True, exist_ok=True)
    for rel in ("sources/3d/.gitkeep", "sources/motion/.gitkeep", "sources/media/.gitkeep"):
        (root / rel).write_text("", encoding="utf-8")
    for pkg in ("scenes/__init__.py", "scenes/blender/__init__.py", "tests/__init__.py"):
        (root / pkg).write_text("", encoding="utf-8")

    stem_rel = f"sources/audio/stems/{proj_name}_Music.wav"
    bed_sha = _write_stereo_bed(root / stem_rel, total_frames * samples_per_frame, sr=sr)

    copy_bank = _STARTER_COPY["zh" if lang.lower().startswith("zh") else "en"]
    narration_scenes = []
    pipeline_scenes = []
    edit_scenes = {}
    storyboard_notes = {}

    for i in range(acts):
        en_tag, zh_title, desc, line = copy_bank[i] if i < len(copy_bank) else (
            f"Scene{i}",
            f"第{i}幕",
            f"Scene {i} action.",
            f"Scene {i} narration." if not lang.lower().startswith("zh") else f"第{i}幕旁白。",
        )
        scene_id = f"Act{i}-{en_tag}"
        component = f"Act{i}_{en_tag}"
        cue_id = f"a{i}.c0"
        take_path = root / "sources/audio/takes" / f"{cue_id}.wav"
        take_sha = _write_voiced_take(take_path, sr=sr, dur_s=1.2, freq=220.0 + 30.0 * i)
        start_frame = i * act_frames
        first_tok = display_tokens(line, lang)[0]
        first_key = token_key(first_tok, lang)

        narration_scenes.append({
            "id": scene_id,
            "start_frame": start_frame,
            "duration_frames": act_frames,
            "cues": [{
                "id": cue_id,
                "offset_frame": round(0.3 * fps),
                "speed": 1.0,
                "text": line,
                "recording_sha256": take_sha,
            }],
        })
        pipeline_scenes.append({
            "id": scene_id,
            "component": component,
            "plate": f"act{i}.mp4",
            "blender": {"module": f"act{i}", "entry": "build"},
        })
        edit_scenes[scene_id] = {
            "events": {
                "start": {"cue": cue_id, "word": first_key, "lead": 0},
            }
        }
        storyboard_notes[scene_id] = {
            "title": [en_tag, zh_title],
            "shots": [["start", desc, desc]],
            "zh": {cue_id: line},
        }

        (root / f"scenes/blender/act{i}.py").write_text(
            f'"""Blender builder for {scene_id}."""\n'
            f"import bpy\n"
            f"from film_engine.blender.scene_clock import scene_clock\n\n\n"
            f"def build(samples: int = 24):\n"
            f'    clock = scene_clock("{scene_id}")\n'
            f"    scene = bpy.context.scene\n"
            f"    scene.cycles.samples = samples\n"
            f"    return scene\n",
            encoding="utf-8",
        )

        (root / f"scenes/anim/src/scenes/{component}.tsx").write_text(
            "import React from 'react';\n"
            "import {AbsoluteFill} from 'remotion';\n"
            "import {PlateLayer} from '../overlays';\n\n"
            f"export const {component}: React.FC = () => (\n"
            "  <AbsoluteFill>\n"
            f'    <PlateLayer sceneId="{scene_id}" />\n'
            "  </AbsoluteFill>\n"
            ");\n",
            encoding="utf-8",
        )

    pipeline_spec = {
        "project": {
            "name": proj_name,
            "brand": proj_brand,
            "composition": "Main",
            "root": "..",
            "canvas": {"width": width, "height": height},
            "defaults": {"width": width, "height": height, "fps": fps, "samples": 24},
        },
        "paths": {
            "narration": "spec/narration.json",
            "timeline": "scenes/anim/src/cueTimeline.json",
            "edit": "spec/edit.json",
            "cameras": "spec/cameras.json",
            "contacts": "spec/contacts.json",
            "projection": "spec/projection.json",
            "audio_design": "spec/sound.json",
            "audio_build": ".cache/audio/build",
            "audio_cache": ".cache/audio/align",
            "audio_voice": "scenes/anim/public/audio/voice.wav",
            "audio_bed": stem_rel,
            "audio_narration": f"out/{proj_name}_Narration.wav",
            "shot_notes": "spec/storyboard.json",
            "storyboard": "docs/storyboard.md",
            "audio_mix": "scenes/anim/public/audio/mix.wav",
            "anim_dir": "scenes/anim",
            "blender_dir": "scenes/blender",
            "public_dir": "scenes/anim/public",
            "plates_dir": "scenes/anim/public/plates",
            "renders_dir": "scenes/anim/public/renders",
            "work_dir": ".work/renders",
            "output_dir": "out",
            "audit_dir": ".archive",
            "audio_takes": "sources/audio/takes",
        },
        "audio": {
            "aligner": {"backend": "energy-proportional", "model": "energy-v1"},
            "pronunciations": {},
            "alignment_overrides": {},
        },
        "transitions": {
            "default_overlap_frames": 12,
            "dissolve_seconds": 0.4,
            "shot_dissolve_seconds": 0.28,
        },
        "subtitles": {
            "title_cue_ids": ["a0.c0"],
            "phrase_fade_seconds": 0.18,
        },
        "audit": {
            "audio_bed_sha256": bed_sha,
            "sample_rate": sr,
            "max_true_peak_db": -0.5,
            "min_audio_correlation": 0.98,
            "max_word_lead_frames": 4,
            "max_word_lag_frames": 1,
        },
        "scenes": pipeline_scenes,
    }

    narration_spec = {
        "fps": fps,
        "engine": "recorded",
        "voice": "default",
        "lang": lang,
        "default_speed": 1.0,
        "retry_speed": 1.0,
        "total_frames": total_frames,
        "spacing_ms": {
            "cue_gap": 300,
            "scene_tail": 200,
            "minimum_gap": 150,
            "subtitle_lead": 60,
            "subtitle_tail": 160,
        },
        "scenes": narration_scenes,
    }

    sound_spec = {
        "mix": {
            "lookahead_ms": 60,
            "release_ms": 180,
            "speech_band_hz": [300, 3200],
            "foley_duck_db": -3.0,
            "foley_band_cut_db": -2.0,
            "speech_duck_db": -6.0,
            "bed_band_cut_db": -4.0,
            "bed_db": -12.0,
            "target_lufs": -16.0,
            "lufs_tolerance": 1.0,
            "ceiling_dbtp": -1.0,
            "limiter_attack_ms": 3.0,
            "limiter_release_ms": 80.0,
        },
        "events": [],
    }

    def write_json(rel: str, obj: object) -> None:
        (root / rel).write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    write_json("spec/pipeline.json", pipeline_spec)
    write_json("spec/narration.json", narration_spec)
    write_json("spec/edit.json", {"lead_frames": 0, "scenes": edit_scenes})
    write_json("spec/cameras.json", {})
    write_json("spec/contacts.json", {})
    write_json("spec/projection.json", {})
    write_json("spec/sound.json", sound_spec)
    write_json("spec/storyboard.json", storyboard_notes)

    remotion_pkg = (Path(film_engine.__file__).resolve().parent / "remotion").as_posix()
    write_json("scenes/anim/package.json", {
        "name": f"{proj_name.lower()}-anim",
        "private": True,
        "version": "0.1.0",
        "scripts": {
            "studio": "remotion studio",
            "check": "tsc --noEmit && film-engine check",
            "voice": "film-engine voice",
            "audio": "npm run voice && npm run mix",
            "mix": "film-engine mix",
        },
        "dependencies": {
            "@film-engine/remotion": f"file:{remotion_pkg}",
            "react": "19.3.1",
            "react-dom": "19.3.1",
            "remotion": "4.0.548",
        },
        "devDependencies": {
            "@types/react": "19.3.3",
            "typescript": "7.0.2",
        },
    })
    write_json("scenes/anim/tsconfig.json", {
        "compilerOptions": {
            "target": "ES2020",
            "module": "ESNext",
            "moduleResolution": "bundler",
            "preserveSymlinks": True,
            "resolveJsonModule": True,
            "jsx": "react-jsx",
            "strict": True,
            "skipLibCheck": True,
            "esModuleInterop": True,
            "noEmit": True,
            "lib": ["DOM", "ES2020"],
        },
        "include": ["src"],
    })
    (root / "scenes/anim/remotion.config.ts").write_text(
        "import {Config} from '@remotion/cli/config';\n\n"
        "Config.setEntryPoint('./src/index.ts');\n"
        "Config.setOverwriteOutput(true);\n",
        encoding="utf-8",
    )
    (root / "scenes/anim/src/index.ts").write_text(
        "import {registerRoot} from 'remotion';\nimport {RemotionRoot} from './Root';\n\nregisterRoot(RemotionRoot);\n",
        encoding="utf-8",
    )
    (root / "scenes/anim/src/theme.ts").write_text(
        "import pipeline from '../../../spec/pipeline.json';\n"
        "import script from '../../../spec/narration.json';\n"
        "import {Easing, interpolate} from 'remotion';\n\n"
        "export const W = pipeline.project.canvas.width;\n"
        "export const H = pipeline.project.canvas.height;\n"
        "export const FPS = script.fps;\n"
        "export const COLORS = {\n"
        "  void: '#111317', grid: '#262B36', white: '#F5F6F7', muted: '#C1CBD7', amber: '#FFC070', emerald: '#83E0B6',\n"
        "} as const;\n"
        "export const SANS = 'Inter, system-ui, sans-serif';\n"
        "export const clamp = {extrapolateLeft: 'clamp', extrapolateRight: 'clamp'} as const;\n"
        "export const TEXT_SHADOW = '0 2px 14px rgba(0,0,0,0.85)';\n"
        "export const easeInOut = Easing.bezier(0.65, 0, 0.35, 1);\n"
        "export const rise = (f: number, s: number, d = 20, easing = easeInOut) =>\n"
        "  interpolate(f, [s, s + d], [0, 1], {...clamp, easing});\n"
        "export const fall = (f: number, s: number, d = 14, easing = easeInOut) => 1 - rise(f, s, d, easing);\n",
        encoding="utf-8",
    )
    (root / "scenes/anim/src/clock.ts").write_text(
        "import {createClock} from '@film-engine/remotion';\nimport {FPS} from './theme';\n\n"
        "export const {useRate, useTick, sceneSpan} = createClock(FPS);\n",
        encoding="utf-8",
    )
    (root / "scenes/anim/src/renderContext.ts").write_text(
        "import {createRenderContext} from '@film-engine/remotion';\n"
        "import pipeline from '../../../spec/pipeline.json';\n\n"
        "export const {PIPELINE, PIPELINE_SCENES, findScene, RenderContext, useRenderContext, defaultPlateDir} =\n"
        "  createRenderContext(pipeline);\n",
        encoding="utf-8",
    )
    (root / "scenes/anim/src/timing.ts").write_text(
        "import {createTiming} from '@film-engine/remotion';\n"
        "import timeline from './cueTimeline.json';\n"
        "import narration from '../../../spec/narration.json';\n"
        "import {FPS, fall, rise} from './theme';\n\n"
        "export const {beat, seconds, duration, takeFrame, smooth, reveal, visible} = createTiming({\n"
        "  narration, timeline, baseFps: FPS, rise, fall,\n});\n",
        encoding="utf-8",
    )
    (root / "scenes/anim/src/overlays.tsx").write_text(
        "import {createOverlays} from '@film-engine/remotion';\n"
        "import script from '../../../spec/narration.json';\n"
        "import coverage from '../../../spec/cameras.json';\n"
        "import timing from './cueTimeline.json';\n"
        "import {sceneSpan, useRate, useTick} from './clock';\n"
        "import {reveal, seconds, smooth, visible} from './timing';\n"
        "import {PIPELINE, findScene, useRenderContext} from './renderContext';\n"
        "import {COLORS, H, SANS, TEXT_SHADOW, W, easeInOut, fall, rise} from './theme';\n\n"
        "export const {FontGate, EngineeringGrid, PlateLayer, TitleScrim, ActEyebrow, TitleLine, CaptionTrace, SimpleSubtitleBar, ShotCue} =\n"
        "  createOverlays({\n"
        "    pipeline: PIPELINE, script, coverage, timing,\n"
        "    clock: {useRate, useTick, sceneSpan},\n"
        "    timingHelpers: {seconds, smooth, reveal, visible},\n"
        "    renderContext: {findScene, useRenderContext},\n"
        "    theme: {W, H, COLORS, SANS, TEXT_SHADOW, easeInOut, rise, fall},\n"
        "  });\n",
        encoding="utf-8",
    )

    scene_imports = "\n".join(
        f"import {{{s['component']}}} from './scenes/{s['component']}';" for s in pipeline_scenes
    )
    scene_map = "\n".join(f"  '{s['id']}': {s['component']}," for s in pipeline_scenes)
    (root / "scenes/anim/src/Root.tsx").write_text(
        "import React from 'react';\n"
        "import {createFilmRoot} from '@film-engine/remotion';\n"
        "import timing from './cueTimeline.json';\n"
        "import script from '../../../spec/narration.json';\n"
        "import {sceneSpan, useRate, useTick} from './clock';\n"
        "import {CaptionTrace, FontGate, SimpleSubtitleBar} from './overlays';\n"
        "import {PIPELINE, PIPELINE_SCENES, RenderContext, defaultPlateDir} from './renderContext';\n"
        "import {COLORS, FPS, H, W, clamp, easeInOut} from './theme';\n"
        f"{scene_imports}\n\n"
        "const components: Record<string, React.FC> = {\n"
        f"{scene_map}\n"
        "};\n\n"
        "export const {RemotionRoot} = createFilmRoot({\n"
        "  pipeline: PIPELINE, script, timeline: timing, components,\n"
        "  renderContext: {PIPELINE_SCENES, RenderContext, defaultPlateDir},\n"
        "  clock: {useRate, useTick, sceneSpan},\n"
        "  overlays: {FontGate, SimpleSubtitleBar, CaptionTrace},\n"
        "  theme: {FPS, W, H, COLORS, clamp, easeInOut},\n"
        "});\n",
        encoding="utf-8",
    )

    (root / ".gitignore").write_text(
        ".DS_Store\n__pycache__/\n*.pyc\nnode_modules/\n/.cache/\n/.work/\n"
        "scenes/anim/public/audio/\nscenes/anim/public/plates/\nscenes/anim/public/renders/\n"
        "scenes/anim/public/uhd/\nout/\n/.archive/\n",
        encoding="utf-8",
    )
    (root / "assets.sh").write_text(
        'export FILM_CONFIG="$PWD/spec/pipeline.json"\n',
        encoding="utf-8",
    )
    (root / "Makefile").write_text(
        "PYTHON ?= python3\nNPM ?= npm\nENGINE ?= film-engine\nSPEC ?= spec/pipeline.json\n\n"
        ".PHONY: verify audit test check storyboard voice mix\n\n"
        "verify:\n\t$(ENGINE) verify --include-toolchains\n\n"
        "audit:\n\t$(ENGINE) audit\n\n"
        "test:\n\t$(PYTHON) -m unittest discover -s tests -p 'test_*.py' -v\n\n"
        "check:\n\t$(NPM) --prefix scenes/anim run check\n\n"
        "storyboard:\n\t$(ENGINE) storyboard --config $(SPEC)\n\n"
        "voice:\n\t$(ENGINE) voice --config $(SPEC)\n\n"
        "mix:\n\t$(ENGINE) mix --config $(SPEC)\n",
        encoding="utf-8",
    )
    (root / "README.md").write_text(
        f"# {proj_brand}\n\nFilm project powered by `film-engine`. See [Storyboard](docs/storyboard.md).\n\n"
        "```bash\nnpm --prefix scenes/anim ci\nmake verify\nmake test\nmake check\n```\n",
        encoding="utf-8",
    )
    (root / "AGENTS.md").write_text(
        "# AGENTS.md\n\nFilm-as-Code project compiled with `film-engine`.\n\n"
        "- `spec/`: Declarative SSOT (`pipeline.json`, `narration.json`, `edit.json`, ...)\n"
        "- `sources/`: Frozen audio takes, music stems, 3D models, media\n"
        "- `scenes/`: Project-specific `blender/` and `anim/` scenes\n"
        "- Run `make verify && make test && make check` after any edit.\n",
        encoding="utf-8",
    )
    (root / "tests/test_project.py").write_text(
        '"""Starter verification tests for this Film-as-Code project."""\n'
        "import unittest\n"
        "from film_engine.tools import teaser\n"
        "from film_engine.tools.assets import load_manifest, verify_manifest\n\n\n"
        "class ProjectTests(unittest.TestCase):\n"
        "    def test_boundaries_and_timeline(self):\n"
        "        manifest, root, _ = load_manifest()\n"
        "        res = verify_manifest(manifest, root, include_toolchains=True)\n"
        "        self.assertTrue(res['ok'], res['errors'])\n"
        "        chk = teaser.check(teaser.load(teaser.DEFAULT_CONFIG), media=False)\n"
        "        self.assertTrue(chk['ok'], chk['errors'])\n",
        encoding="utf-8",
    )

    write_json("assets.manifest.json", {
        "version": 1,
        "rules": {"forbid_tracked_ignored": True, "forbid_sources_in_outputs": True},
        "sources": [
            {"id": "music-bed", "path": stem_rel, "storage": "git", "sha256": bed_sha},
            {"id": "voice-takes", "path": "sources/audio/takes", "storage": "git", "glob": "*.wav", "hash_source": "spec/narration.json"},
        ],
        "toolchains": [
            {"id": "anim-node-modules", "path": "scenes/anim/node_modules", "optional": True},
        ],
        "cache": [
            {"id": "work", "path": ".work", "clean_mode": "subdirs"},
            {"id": "audio-cache", "path": ".cache/audio", "clean_mode": "contents"},
            {"id": "blender-cache", "path": ".cache/blender", "clean_mode": "contents"},
            {"id": "render-plates", "path": "scenes/anim/public/plates", "clean_mode": "contents"},
            {"id": "native-renders", "path": "scenes/anim/public/renders", "clean_mode": "dir"},
            {"id": "uhd-renders", "path": "scenes/anim/public/uhd", "clean_mode": "dir"},
            {"id": "public-audio", "path": "scenes/anim/public/audio", "clean_mode": "contents"},
        ],
        "releases": [
            {"id": "out", "path": "out"},
            {"id": "archive", "path": ".archive"},
        ],
    })

    pipeline = load_pipeline(root / "spec/pipeline.json")
    generate_voice(pipeline)
    for doc_path, body in build_storyboard_docs(pipeline).items():
        doc_path.write_text(body, encoding="utf-8")
    manifest, mroot, mfile = load_manifest(root=root)
    pin_manifest(manifest, mroot, mfile, tier="sources")

    if init_git:
        subprocess.run(["git", "init", "-b", "main", "-q"], cwd=root, check=True)

    return root


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Target directory for the new film project")
    parser.add_argument("--name", default=None)
    parser.add_argument("--brand", default=None)
    parser.add_argument("--lang", default="en")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--acts", type=int, default=2)
    parser.add_argument("--git", action="store_true", help="Initialize a git repository")
    args = parser.parse_args()
    dest = scaffold_project(
        args.directory,
        name=args.name,
        brand=args.brand,
        lang=args.lang,
        fps=args.fps,
        width=args.width,
        height=args.height,
        acts=args.acts,
        init_git=args.git,
    )
    print(f"Initialized Film-as-Code project at {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
