# film-engine

Project-agnostic **Film-as-Code** compiler, shared Remotion toolkit, and verification engine. Given a project workspace with declarative `spec/*.json`, `sources/`, and project-specific Blender/Remotion scenes, `film-engine` compiles a single editorial clock across:

- **Audio & Multilingual Alignment** (`film_engine.audio`): take splicing, pluggable speech alignment (`ctc-onnx`, `ctc-zh-onnx`, `whisper`, `energy-proportional`), pluggable TTS backends, telemetry-fitted servo noise, Foley synthesis, and EBU R128 loudness mastering.
- **Blender Cycles Orchestration** (`film_engine.blender`): retimed scene clock, centered exposure sampling, multi-camera switching, motion telemetry capture, declarative `post_build` hooks, and restartable multi-GPU rendering.
- **Remotion Compositor & Shared UI** (`@film-engine/remotion` under `film_engine/remotion/`): `createClock`, `createRenderContext`, `createTiming`, `createOverlays`, `createFilmRoot`, plus manifest-aliased headless `master.cjs` runner.
- **Scaffolding, Verification & Asset Guard** (`film_engine.tools`): `film-engine init` project generator, 5-tier asset boundary verification, caption/ink auditing, matched-filter Foley auditing, storyboard generation, and A/B review boards.

## Install

```bash
pip install -e .
```

## CLI

```bash
film-engine init my-film --lang en --git   # scaffold a new 5-layer project (supports en / zh)
film-engine check                          # manifest + storyboard + timeline consistency
film-engine verify --include-toolchains    # 5-tier asset boundary & SHA-256 checks
film-engine audit                          # disk usage per tier
film-engine storyboard                     # generate docs/storyboard.md
film-engine voice                          # align takes & build cueTimeline.json
film-engine mix                            # mix bed + voice + Foley
```
