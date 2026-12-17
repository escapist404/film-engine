#!/usr/bin/env python3
"""Manifest-driven 5-tier repository asset boundary audit, verification, pinning, and cleanup."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

TIERS = ("sources", "toolchains", "cache", "releases")


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 of a file in streaming chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def format_bytes(size: int) -> str:
    """Format byte count as a human-readable IEC-style unit."""
    value = float(size)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024.0 or unit == "TiB":
            return f"{int(value)} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024.0
    return f"{size} B"


def path_size(path: Path) -> int:
    """Return total byte size of a file or directory tree without following symlinks."""
    if not path.exists() and not path.is_symlink():
        return 0
    if path.is_symlink():
        return path.lstat().st_size
    if path.is_file():
        return path.stat().st_size
    total = 0
    for dirpath, _dirnames, filenames in os.walk(path, followlinks=False):
        dp = Path(dirpath)
        for name in filenames:
            fp = dp / name
            try:
                total += fp.lstat().st_size
            except OSError:
                pass
    return total


def _is_relative_to(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _paths_overlap(a: Path, b: Path) -> bool:
    return _is_relative_to(a, b) or _is_relative_to(b, a)


def load_manifest(
    manifest_path: Path | None = None,
    root: Path | None = None,
) -> tuple[dict, Path, Path]:
    """Load assets.manifest.json and resolve (manifest_dict, repo_root, manifest_file)."""
    if manifest_path is not None:
        mfile = Path(manifest_path).resolve()
        repo_root = Path(root).resolve() if root is not None else mfile.parent
    elif root is not None:
        repo_root = Path(root).resolve()
        mfile = repo_root / "assets.manifest.json"
    else:
        base = Path.cwd().resolve()
        mfile = None
        for parent in (base, *base.parents[:5]):
            candidate = parent / "assets.manifest.json"
            if candidate.is_file():
                mfile = candidate.resolve()
                break
        if mfile is None:
            for parent in Path(__file__).resolve().parents[:4]:
                candidate = parent / "assets.manifest.json"
                if candidate.is_file():
                    mfile = candidate.resolve()
                    break
        if mfile is None:
            raise FileNotFoundError(
                "Could not locate assets.manifest.json; pass --manifest or --root."
            )
        repo_root = mfile.parent
    data = json.loads(mfile.read_text(encoding="utf-8"))
    return data, repo_root, mfile


def _ensure_git_repo(root: Path) -> None:
    res = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "--is-inside-work-tree"],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0 or res.stdout.strip() != "true":
        raise RuntimeError(f"Not a git working tree: {root}")


def _git_ls_files(root: Path, pathspec: str | None = None, *, others_unignored: bool = False) -> list[str]:
    cmd = ["git", "-C", str(root), "ls-files", "-z"]
    if others_unignored:
        cmd.extend(["--others", "--exclude-standard"])
    if pathspec is not None:
        cmd.extend(["--", pathspec])
    res = subprocess.run(cmd, capture_output=True, check=True)
    raw = res.stdout.decode("utf-8", errors="surrogateescape")
    return [item for item in raw.split("\0") if item]


def _git_check_ignore(root: Path, rel_paths: list[str]) -> set[str]:
    """Return subset of rel_paths matched by .gitignore (uses --no-index so tracked files are checked)."""
    unique = list(dict.fromkeys(p for p in rel_paths if p))
    if not unique:
        return set()
    payload = ("\0".join(unique) + "\0").encode("utf-8", errors="surrogateescape")
    res = subprocess.run(
        ["git", "-C", str(root), "check-ignore", "--no-index", "--stdin", "-z"],
        input=payload,
        capture_output=True,
        check=False,
    )
    if res.returncode not in (0, 1):
        err = res.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"git check-ignore failed ({res.returncode}): {err}")
    raw = res.stdout.decode("utf-8", errors="surrogateescape")
    return {item for item in raw.split("\0") if item}


def _default_probes(root: Path, entry: dict) -> list[str]:
    explicit = entry.get("ignore_probes")
    if explicit:
        return [p.rstrip("/") for p in explicit]
    rel = entry["path"].rstrip("/")
    target = (root / rel).resolve()
    if target.is_file():
        return [rel]
    return [f"{rel}/__probe__"]


def _verify_required_files(
    root: Path,
    base_dir: Path,
    entry: dict,
    *,
    optional: bool,
    errors: list[str],
    warnings: list[str],
) -> None:
    eid = entry["id"]
    for item in entry.get("required_files", []):
        if isinstance(item, str):
            subpath, expected_sha = item, None
        else:
            subpath, expected_sha = item["path"], item.get("sha256")
        fp = (base_dir / subpath).resolve()
        rel_disp = fp.relative_to(root).as_posix() if _is_relative_to(fp, root) else str(fp)
        if not fp.is_file():
            msg = f"[{eid}] missing required file: {rel_disp}"
            if optional:
                warnings.append(msg)
            else:
                errors.append(msg)
            continue
        if expected_sha:
            actual_sha = sha256_file(fp)
            if actual_sha != expected_sha:
                errors.append(
                    f"[{eid}] sha256 mismatch for {rel_disp}: expected {expected_sha}, got {actual_sha}"
                )


def verify_manifest(
    manifest: dict,
    root: Path,
    *,
    include_toolchains: bool = False,
) -> dict:
    """Enforce 5-tier boundary invariants against .gitignore, git index, and file hashes."""
    root = Path(root).resolve()
    errors: list[str] = []
    warnings: list[str] = []
    rules = manifest.get("rules", {})

    try:
        _ensure_git_repo(root)
    except RuntimeError as exc:
        return {"ok": False, "errors": [str(exc)], "warnings": warnings}

    tracked = _git_ls_files(root)
    if rules.get("forbid_tracked_ignored", True):
        conflicts = sorted(_git_check_ignore(root, tracked))
        for rel in conflicts:
            errors.append(f"[forbid_tracked_ignored] tracked file is matched by .gitignore: {rel}")

    sources = manifest.get("sources", [])
    toolchains = manifest.get("toolchains", [])
    caches = manifest.get("cache", [])
    releases = manifest.get("releases", [])

    if rules.get("forbid_sources_in_outputs", True):
        outputs = [("cache", c) for c in caches] + [("releases", r) for r in releases]
        for src in sources:
            sp = (root / src["path"]).resolve()
            for tier_name, out in outputs:
                op = (root / out["path"]).resolve()
                if _paths_overlap(sp, op):
                    errors.append(
                        f"[forbid_sources_in_outputs] source '{src['id']}' ({src['path']}) "
                        f"overlaps {tier_name} '{out['id']}' ({out['path']})"
                    )

    for src in sources:
        eid = src["id"]
        rel = src["path"].rstrip("/")
        p = (root / rel).resolve()
        storage = src.get("storage", "git")

        if not p.exists():
            errors.append(f"[sources:{eid}] missing path: {rel}")
        else:
            if src.get("sha256"):
                if not p.is_file():
                    errors.append(f"[sources:{eid}] expected file for sha256 check: {rel}")
                else:
                    actual = sha256_file(p)
                    if actual != src["sha256"]:
                        errors.append(
                            f"[sources:{eid}] sha256 mismatch for {rel}: expected {src['sha256']}, got {actual}"
                        )
            _verify_required_files(root, p, src, optional=False, errors=errors, warnings=warnings)
            if src.get("glob") and p.is_dir():
                matches = [m for m in p.glob(src["glob"]) if m.is_file()]
                if not matches:
                    errors.append(f"[sources:{eid}] no files matching '{src['glob']}' under {rel}")
                elif storage == "git":
                    match_rels = [m.relative_to(root).as_posix() for m in matches]
                    ignored_matches = sorted(_git_check_ignore(root, match_rels))
                    for mrel in ignored_matches:
                        errors.append(f"[sources:{eid}] git-managed source file is ignored: {mrel}")

        if src.get("hash_source"):
            hs = (root / src["hash_source"]).resolve()
            if not hs.is_file():
                errors.append(f"[sources:{eid}] missing hash_source: {src['hash_source']}")

        if storage == "git":
            probes = [rel] if p.is_file() else [f"{rel}/__probe__"]
            if _git_check_ignore(root, probes):
                errors.append(f"[sources:{eid}] storage='git' path is matched by .gitignore: {rel}")
        elif storage == "external":
            probes = _default_probes(root, src)
            ignored = _git_check_ignore(root, probes)
            for probe in probes:
                if probe not in ignored:
                    errors.append(f"[sources:{eid}] storage='external' path must be ignored by .gitignore: {probe}")
            tracked_here = _git_ls_files(root, rel)
            for item in tracked_here:
                errors.append(f"[sources:{eid}] storage='external' file is tracked in git: {item}")
        else:
            errors.append(f"[sources:{eid}] unsupported storage mode: {storage!r}")

    for tc in toolchains:
        eid = tc["id"]
        rel = tc["path"].rstrip("/")
        p = (root / rel).resolve()
        probes = _default_probes(root, tc)
        ignored = _git_check_ignore(root, probes)
        for probe in probes:
            if probe not in ignored:
                errors.append(f"[toolchains:{eid}] must be ignored by .gitignore: {probe}")
        for item in _git_ls_files(root, rel):
            errors.append(f"[toolchains:{eid}] toolchain file must not be tracked in git: {item}")

        if include_toolchains:
            optional = bool(tc.get("optional", False))
            if not p.exists():
                msg = f"[toolchains:{eid}] missing toolchain path: {rel}"
                if optional:
                    warnings.append(msg)
                else:
                    errors.append(msg)
            else:
                _verify_required_files(root, p, tc, optional=optional, errors=errors, warnings=warnings)

    for tier_name, entries in (("cache", caches), ("releases", releases)):
        for entry in entries:
            eid = entry["id"]
            rel = entry["path"].rstrip("/")
            p = (root / rel).resolve()
            probes = _default_probes(root, entry)
            ignored = _git_check_ignore(root, probes)
            for probe in probes:
                if probe not in ignored:
                    errors.append(f"[{tier_name}:{eid}] must be ignored by .gitignore: {probe}")
            for item in _git_ls_files(root, rel):
                errors.append(f"[{tier_name}:{eid}] tracked file inside {tier_name}: {item}")
            if p.exists():
                for item in _git_ls_files(root, rel, others_unignored=True):
                    errors.append(f"[{tier_name}:{eid}] unignored file inside {tier_name}: {item}")

    return {"ok": len(errors) == 0, "errors": errors, "warnings": warnings}


def audit_manifest(manifest: dict, root: Path, *, include_toolchains: bool = False) -> dict:
    """Measure disk usage per manifest tier/entry, free space, .git size, and run verification."""
    root = Path(root).resolve()
    usage = shutil.disk_usage(root)
    git_dir = root / ".git"
    git_bytes = path_size(git_dir) if git_dir.exists() else 0

    tiers_report: dict[str, list[dict]] = {}
    tier_totals: dict[str, int] = {}
    for tier in TIERS:
        rows = []
        total = 0
        for entry in manifest.get(tier, []):
            p = (root / entry["path"]).resolve()
            sz = path_size(p)
            total += sz
            rows.append({
                "id": entry["id"],
                "path": entry["path"],
                "exists": p.exists(),
                "bytes": sz,
                "human": format_bytes(sz),
            })
        tiers_report[tier] = rows
        tier_totals[tier] = total

    check = verify_manifest(manifest, root, include_toolchains=include_toolchains)
    return {
        "root": str(root),
        "disk": {
            "total_bytes": usage.total,
            "used_bytes": usage.used,
            "free_bytes": usage.free,
            "free_human": format_bytes(usage.free),
            "total_human": format_bytes(usage.total),
        },
        "git_bytes": git_bytes,
        "git_human": format_bytes(git_bytes),
        "tier_totals": {k: {"bytes": v, "human": format_bytes(v)} for k, v in tier_totals.items()},
        "tiers": tiers_report,
        "verify": check,
    }


def pin_manifest(
    manifest: dict,
    root: Path,
    manifest_path: Path,
    *,
    tier: str = "all",
) -> dict:
    """Recompute SHA-256 digests for existing source/toolchain files and save the manifest."""
    root = Path(root).resolve()
    target_tiers = ("sources", "toolchains") if tier == "all" else (tier,)
    updated: list[str] = []
    skipped: list[str] = []

    for tier_name in target_tiers:
        for entry in manifest.get(tier_name, []):
            p = (root / entry["path"]).resolve()
            if "sha256" in entry or (p.is_file() and "required_files" not in entry):
                if p.is_file():
                    entry["sha256"] = sha256_file(p)
                    updated.append(entry["path"])
                else:
                    skipped.append(entry["path"])
            for idx, item in enumerate(entry.get("required_files", [])):
                if isinstance(item, str):
                    subpath = item
                    item_obj = {"path": subpath}
                    entry["required_files"][idx] = item_obj
                else:
                    subpath = item["path"]
                    item_obj = item
                fp = (p / subpath).resolve()
                if fp.is_file():
                    item_obj["sha256"] = sha256_file(fp)
                    updated.append(fp.relative_to(root).as_posix())
                else:
                    skipped.append(f"{entry['path'].rstrip('/')}/{subpath}")

    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"updated": updated, "skipped": skipped, "manifest": str(manifest_path)}


def clean_manifest(
    manifest: dict,
    root: Path,
    *,
    only: list[str] | None = None,
    include_releases: bool = False,
    apply: bool = False,
) -> dict:
    """Dry-run or remove declared cache (and optionally release) entries without touching sources."""
    root = Path(root).resolve()
    protected_sources = [(s["id"], (root / s["path"]).resolve()) for s in manifest.get("sources", [])]

    eligible = list(manifest.get("cache", []))
    if include_releases:
        eligible.extend(manifest.get("releases", []))

    by_id = {entry["id"]: entry for entry in eligible}
    if only:
        unknown = [name for name in only if name not in by_id]
        if unknown:
            raise ValueError(f"Unknown clean target ID(s): {', '.join(unknown)}")
        selected = [by_id[name] for name in only]
    else:
        selected = eligible

    candidates: list[dict] = []
    total_bytes = 0
    for entry in selected:
        p = (root / entry["path"]).resolve()
        if not p.exists():
            continue
        for sid, spath in protected_sources:
            if _paths_overlap(p, spath):
                raise RuntimeError(
                    f"Refusing to clean '{entry['id']}' ({entry['path']}): overlaps source '{sid}'"
                )

        mode = entry.get("clean_mode", "contents")
        keep = set(entry.get("keep", []))
        targets: list[Path] = []
        if mode == "dir":
            if not keep:
                targets = [p]
            else:
                targets = [c for c in sorted(p.iterdir()) if c.name not in keep]
        elif mode == "subdirs":
            if p.is_dir():
                targets = [c for c in sorted(p.iterdir()) if c.is_dir() and c.name not in keep]
        elif mode == "contents":
            if p.is_dir():
                targets = [c for c in sorted(p.iterdir()) if c.name not in keep]
        else:
            raise ValueError(f"Unsupported clean_mode {mode!r} in '{entry['id']}'")

        for target in targets:
            for sid, spath in protected_sources:
                if _paths_overlap(target, spath):
                    raise RuntimeError(
                        f"Refusing to clean {target}: overlaps source '{sid}'"
                    )
            sz = path_size(target)
            total_bytes += sz
            rel_target = target.relative_to(root).as_posix()
            if apply:
                if target.is_symlink() or target.is_file():
                    target.unlink()
                else:
                    shutil.rmtree(target)
            candidates.append({
                "id": entry["id"],
                "path": rel_target,
                "bytes": sz,
                "human": format_bytes(sz),
                "deleted": apply,
            })

    return {
        "applied": apply,
        "count": len(candidates),
        "total_bytes": total_bytes,
        "total_human": format_bytes(total_bytes),
        "items": candidates,
    }


def _print_audit(report: dict) -> None:
    disk = report["disk"]
    print(f"Root: {report['root']}")
    print(f"Disk: {disk['free_human']} free / {disk['total_human']} total")
    print(f"Git:  {report['git_human']}")
    print("\nTiers:")
    for tier in TIERS:
        tinfo = report["tier_totals"][tier]
        print(f"  {tier:<10} {tinfo['human']:>10}")
        for row in report["tiers"][tier]:
            mark = "OK" if row["exists"] else "missing"
            print(f"    - {row['id']:<24} {row['human']:>10}  [{mark}]  {row['path']}")
    v = report["verify"]
    print(f"\nBoundary check: {'PASS' if v['ok'] else 'FAIL'} ({len(v['errors'])} errors, {len(v['warnings'])} warnings)")
    for w in v["warnings"]:
        print(f"  WARN: {w}")
    for e in v["errors"]:
        print(f"  ERR:  {e}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    for name in ("audit", "verify", "pin", "clean"):
        sp = sub.add_parser(name)
        sp.add_argument("--manifest", type=Path, default=None, help="Path to assets.manifest.json")
        sp.add_argument("--root", type=Path, default=None, help="Repository root directory")
        if name in ("audit", "verify"):
            sp.add_argument("--include-toolchains", action="store_true", help="Verify external toolchain files & hashes")
        if name == "pin":
            sp.add_argument("--tier", choices=("sources", "toolchains", "all"), default="all")
        if name == "clean":
            sp.add_argument("--only", nargs="+", default=None, help="Specific cache/release entry IDs to clean")
            sp.add_argument("--include-releases", action="store_true", help="Also clean declared release directories")
            sp.add_argument("--apply", action="store_true", help="Actually delete files (default is dry-run)")

    args = parser.parse_args(argv)
    manifest, root, mpath = load_manifest(args.manifest, args.root)

    if args.cmd == "audit":
        report = audit_manifest(manifest, root, include_toolchains=args.include_toolchains)
        _print_audit(report)
        return 0 if report["verify"]["ok"] else 1

    if args.cmd == "verify":
        res = verify_manifest(manifest, root, include_toolchains=args.include_toolchains)
        for w in res["warnings"]:
            print(f"WARN: {w}", file=sys.stderr)
        for e in res["errors"]:
            print(f"ERR:  {e}", file=sys.stderr)
        if res["ok"]:
            print(f"Asset boundary verification passed ({len(res['warnings'])} warnings).")
            return 0
        return 1

    if args.cmd == "pin":
        res = pin_manifest(manifest, root, mpath, tier=args.tier)
        print(f"Pinned {len(res['updated'])} file(s) in {res['manifest']} ({len(res['skipped'])} skipped).")
        return 0

    if args.cmd == "clean":
        res = clean_manifest(
            manifest,
            root,
            only=args.only,
            include_releases=args.include_releases,
            apply=args.apply,
        )
        mode_label = "Removed" if res["applied"] else "Dry-run (would remove)"
        for item in res["items"]:
            print(f"  [{item['id']}] {item['human']:>10}  {item['path']}")
        print(f"{mode_label}: {res['count']} item(s), {res['total_human']}.")
        if not res["applied"] and res["count"] > 0:
            print("Re-run with --apply to delete.")
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
