"""Ensure film_engine contains zero project-specific hardcodings or stale repo imports."""
from __future__ import annotations

from pathlib import Path
import re
import unittest

ENGINE_DIR = Path(__file__).resolve().parents[1] / "film_engine"
FORBIDDEN_PATTERNS = (
    re.compile(r"regain", re.IGNORECASE),
    re.compile(r"\bAct[0-7]\b"),
    re.compile(r"GPT-6"),
    re.compile(r"\bVLMs\b"),
    re.compile(r"regain_studio"),
    re.compile(r"\bfrom pipeline\.(audio|blender|tools|preview)\b"),
    re.compile(r"m1_voice"),
    re.compile(r"supertonic-3"),
    re.compile(r"wav2vec2-base-960h"),
    re.compile(r"RFM_PROFILES_PATH"),
    re.compile(r"lab_finish"),
    re.compile(r"\bFranka\b"),
    re.compile(r"a4\.timely"),
)


class EnginePurityTests(unittest.TestCase):
    def test_no_project_specific_strings_or_imports(self):
        hits: list[str] = []
        for path in sorted(ENGINE_DIR.rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts or path.suffix not in (".py", ".cjs", ".html", ".ts", ".tsx"):
                continue
            text = path.read_text(encoding="utf-8")
            for lineno, line in enumerate(text.splitlines(), 1):
                for pat in FORBIDDEN_PATTERNS:
                    if pat.search(line):
                        hits.append(f"{path.relative_to(ENGINE_DIR)}:{lineno}: {pat.pattern}: {line.strip()}")
        self.assertEqual(hits, [], msg="\n".join(hits))


if __name__ == "__main__":
    unittest.main()
