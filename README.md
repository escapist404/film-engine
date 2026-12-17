# film-engine

Project-agnostic **Film-as-Code** compiler and verification engine. Given a project workspace with declarative `spec/*.json`, `sources/`, and project-specific Blender/Remotion scenes, `film-engine` compiles a single editorial clock across:

- **Audio & Foley** (`film_engine.audio`): take splicing, Wav2Vec2 CTC word alignment, telemetry-fitted servo noise, Foley synthesis, and EBU R128 loudness mastering.
- **Blender Cycles Orchestration** (`film_engine.blender`): retimed scene clock, centered exposure sampling, multi-camera switching, motion telemetry capture, and restartable multi-GPU rendering.
- **Remotion Compositor Runner** (`film_engine.remotion`): manifest-aliased headless bundling and frame-range rendering.
- **Verification & Asset Guard** (`film_engine.tools`): 5-tier asset boundary verification, caption/ink auditing, matched-filter Foley auditing, storyboard generation, and A/B review boards.

## Install

```bash
pip install -e .
```

## CLI

Run inside any compatible film project directory (auto-discovers `spec/pipeline.json` or `pipeline.json` from CWD or `FILM_CONFIG`):

```bash
film-engine check
film-engine verify --include-toolchains
film-engine audit
film-engine storyboard
film-engine voice
film-engine mix
```
