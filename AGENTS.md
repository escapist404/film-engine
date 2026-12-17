# AGENTS.md

`film-engine` is a **pure, project-agnostic Film-as-Code engine**.

## Purity Contract

- **Zero project-specific strings or assets**: Never hardcode project names, scene IDs (`Act0`, `Act1`, ...), custom vocabulary tables, model/voice names, or brand components inside `film_engine/`.
- **Dynamic project discovery**: All project paths, aligner/TTS backends, pronunciations, alignment overrides, brand names, and scene registrations are loaded from the caller project's `spec/pipeline.json` (discovered via `--config`, `FILM_CONFIG`/`TEASER_CONFIG`, or upward search from CWD) and `assets.manifest.json`.
- **Shared Packages**:
  - Python engine & CLI: `film_engine/{audio,blender,tools}` (`film-engine init`, `check`, `verify`, ...)
  - Remotion toolkit: `film_engine/remotion/` (`@film-engine/remotion` + `master.cjs`)
- **Parity**: `film_engine/tools/assets.py` is kept identical to the `repo-asset-boundaries` skill script.

## Verification

```bash
python3 -m unittest discover -s tests -p 'test_*.py' -v
```
