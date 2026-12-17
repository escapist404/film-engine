"""Standalone unit tests for film_engine.tools.assets."""
from __future__ import annotations

from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

from film_engine.tools.assets import (
    clean_manifest,
    pin_manifest,
    sha256_file,
    verify_manifest,
)


def _init_git(root: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=root, check=True)


class AssetGuardStandaloneTests(unittest.TestCase):
    def test_forbid_tracked_ignored(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _init_git(root)
            (root / "assets").mkdir()
            (root / "assets" / "model.glb").write_bytes(b"glb")
            subprocess.run(["git", "add", "assets/model.glb"], cwd=root, check=True)
            (root / ".gitignore").write_text("/assets/\n", encoding="utf-8")
            manifest = {
                "version": 1,
                "rules": {"forbid_tracked_ignored": True, "forbid_sources_in_outputs": True},
                "sources": [{"id": "models", "path": "assets", "storage": "git"}],
                "toolchains": [],
                "cache": [],
                "releases": [],
            }
            res = verify_manifest(manifest, root)
            self.assertFalse(res["ok"])
            self.assertTrue(any("forbid_tracked_ignored" in e for e in res["errors"]), res["errors"])

    def test_forbid_sources_in_outputs(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _init_git(root)
            (root / "out").mkdir()
            (root / "out" / "stem.wav").write_bytes(b"wav")
            (root / ".gitignore").write_text("out/\n", encoding="utf-8")
            manifest = {
                "version": 1,
                "rules": {"forbid_tracked_ignored": True, "forbid_sources_in_outputs": True},
                "sources": [{"id": "stem", "path": "out/stem.wav", "storage": "external"}],
                "toolchains": [],
                "cache": [],
                "releases": [{"id": "out", "path": "out"}],
            }
            res = verify_manifest(manifest, root)
            self.assertFalse(res["ok"])
            self.assertTrue(any("forbid_sources_in_outputs" in e for e in res["errors"]), res["errors"])

    def test_sha256_mismatch_caught(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _init_git(root)
            (root / "stems").mkdir()
            stem = root / "stems" / "bed.wav"
            stem.write_bytes(b"original")
            (root / ".gitignore").write_text("out/\n", encoding="utf-8")
            mpath = root / "assets.manifest.json"
            manifest = {
                "version": 1,
                "rules": {"forbid_tracked_ignored": True, "forbid_sources_in_outputs": True},
                "sources": [{"id": "bed", "path": "stems/bed.wav", "storage": "git", "sha256": ""}],
                "toolchains": [],
                "cache": [],
                "releases": [{"id": "out", "path": "out"}],
            }
            pin_manifest(manifest, root, mpath, tier="sources")
            self.assertEqual(manifest["sources"][0]["sha256"], sha256_file(stem))
            self.assertTrue(verify_manifest(manifest, root)["ok"])
            stem.write_bytes(b"tampered")
            res = verify_manifest(manifest, root)
            self.assertFalse(res["ok"])
            self.assertTrue(any("sha256 mismatch" in e for e in res["errors"]), res["errors"])

    def test_clean_subdirs_dry_run_and_apply(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _init_git(root)
            (root / ".gitignore").write_text("/.work/\n", encoding="utf-8")
            work = root / ".work"
            (work / "old-exp").mkdir(parents=True)
            (work / "old-exp" / "frame.png").write_bytes(b"12345")
            (work / "baseline").mkdir()
            (work / "baseline" / "keep.txt").write_text("keep", encoding="utf-8")
            script = work / "helper.py"
            script.write_text("print('hi')\n", encoding="utf-8")

            manifest = {
                "version": 1,
                "sources": [],
                "toolchains": [],
                "cache": [
                    {"id": "work", "path": ".work", "clean_mode": "subdirs", "keep": ["baseline"]}
                ],
                "releases": [],
            }
            dry = clean_manifest(manifest, root, only=["work"], apply=False)
            self.assertEqual(dry["count"], 1)
            self.assertEqual(dry["items"][0]["path"], ".work/old-exp")
            self.assertTrue((work / "old-exp").exists())

            applied = clean_manifest(manifest, root, only=["work"], apply=True)
            self.assertEqual(applied["count"], 1)
            self.assertFalse((work / "old-exp").exists())
            self.assertTrue((work / "baseline" / "keep.txt").is_file())
            self.assertTrue(script.is_file())


if __name__ == "__main__":
    unittest.main()
