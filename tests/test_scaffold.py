"""End-to-end tests for `film-engine init` project scaffolding in EN and ZH."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from film_engine.tools import teaser
from film_engine.tools.assets import load_manifest, verify_manifest
from film_engine.tools.scaffold import scaffold_project


class ScaffoldTests(unittest.TestCase):
    def test_scaffold_en_and_zh_projects_pass_all_checks(self):
        for lang in ("en", "zh"):
            with self.subTest(lang=lang), TemporaryDirectory() as tmp:
                root = scaffold_project(Path(tmp) / f"demo_{lang}", lang=lang, acts=2, init_git=True)
                self.assertTrue((root / "docs/storyboard.md").is_file())
                self.assertTrue((root / "scenes/anim/src/cueTimeline.json").is_file())
                self.assertGreater((root / "scenes/anim/src/cueTimeline.json").stat().st_size, 0)

                manifest, mroot, _ = load_manifest(root=root)
                v_res = verify_manifest(manifest, mroot, include_toolchains=True)
                self.assertTrue(v_res["ok"], msg=v_res["errors"])

                t_res = teaser.check(teaser.load(root / "spec/pipeline.json"), media=False)
                self.assertTrue(t_res["ok"], msg=t_res["errors"])


if __name__ == "__main__":
    unittest.main()
