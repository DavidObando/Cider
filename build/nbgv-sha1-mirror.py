#!/usr/bin/env python3
"""Synchronize a lightweight SHA-1 Git mirror in out/.nbgv-sha1-repo when the repository uses SHA-256 object format.

Nerdbank.GitVersioning (ManagedGit and LibGit2Sharp) only parses 40-char SHA-1 object IDs.
By fast-exporting the commit/tag graph into a cached SHA-1 mirror under out/.nbgv-sha1-repo,
both MSBuild's GetBuildVersion task and the `nbgv` CLI compute exact commit heights, branch/tag
publicReleaseRefSpec rules, and version.json settings.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import IO

try:
    import fcntl
except ImportError:
    fcntl = None  # type: ignore[assignment]

try:
    import msvcrt
except ImportError:
    msvcrt = None  # type: ignore[assignment]


def acquire_lock(handle: IO[str]) -> None:
    if fcntl is not None:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
    elif msvcrt is not None:
        msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)


def run_git(cwd: Path, *args: str, input_bytes: bytes | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(cwd), *args],
        input=input_bytes,
        capture_output=True,
        check=True,
    )


def compute_source_stamp(repo_root: Path) -> str:
    head = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    sym = subprocess.run(
        ["git", "-C", str(repo_root), "symbolic-ref", "-q", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    tags = subprocess.run(
        ["git", "-C", str(repo_root), "tag", "--points-at", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    vj = repo_root / "version.json"
    vj_hash = hashlib.sha256(vj.read_bytes()).hexdigest() if vj.is_file() else ""
    return f"{head}|{sym}|{tags}|{vj_hash}"


def ensure_sha1_mirror(repo_root: Path) -> Path:
    out_dir = repo_root / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_path = out_dir / ".nbgv-sha1-repo.lock"
    mirror_dir = out_dir / ".nbgv-sha1-repo"
    stamp_file = mirror_dir / ".source-stamp"

    with open(lock_path, "w", encoding="utf-8") as lock_handle:
        acquire_lock(lock_handle)
        wanted_stamp = compute_source_stamp(repo_root)
        if (mirror_dir / ".git").is_dir() and stamp_file.is_file():
            if stamp_file.read_text(encoding="utf-8").strip() == wanted_stamp:
                return mirror_dir

        if mirror_dir.exists():
            shutil.rmtree(mirror_dir)
        mirror_dir.mkdir(parents=True, exist_ok=True)

        run_git(mirror_dir, "init", "--object-format=sha1", "-q")
        run_git(mirror_dir, "config", "user.name", "Cider Build")
        run_git(mirror_dir, "config", "user.email", "build@cider.local")

        export_proc = run_git(
            repo_root,
            "fast-export",
            "--signed-tags=strip",
            "--refspec",
            "refs/*:refs/*",
            "--refspec",
            "HEAD:refs/heads/__cider_head",
            "--all",
            "HEAD",
        )
        if export_proc.stdout:
            run_git(mirror_dir, "fast-import", "--quiet", input_bytes=export_proc.stdout)

        head_sym = subprocess.run(
            ["git", "-C", str(repo_root), "symbolic-ref", "-q", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        if head_sym.returncode == 0 and head_sym.stdout.strip():
            ref_name = head_sym.stdout.strip()
            branch_short = ref_name.removeprefix("refs/heads/")
            subprocess.run(
                ["git", "-C", str(mirror_dir), "checkout", "-q", "-f", branch_short],
                check=False,
            )
        else:
            tags_at_head = subprocess.run(
                ["git", "-C", str(repo_root), "tag", "--points-at", "HEAD"],
                capture_output=True,
                text=True,
                check=False,
            )
            first_tag = (tags_at_head.stdout.strip().splitlines() or [""])[0]
            if first_tag:
                subprocess.run(
                    ["git", "-C", str(mirror_dir), "checkout", "-q", "-f", f"refs/tags/{first_tag}"],
                    check=False,
                )
            else:
                expected_count = subprocess.run(
                    ["git", "-C", str(repo_root), "rev-list", "--count", "HEAD"],
                    capture_output=True,
                    text=True,
                    check=False,
                ).stdout.strip()
                subprocess.run(
                    [
                        "git",
                        "-C",
                        str(mirror_dir),
                        "checkout",
                        "-q",
                        "-f",
                        "-B",
                        "__cider_detached_head",
                        "refs/heads/__cider_head",
                    ],
                    check=False,
                )
                if expected_count:
                    mirror_count = subprocess.run(
                        ["git", "-C", str(mirror_dir), "rev-list", "--count", "HEAD"],
                        capture_output=True,
                        text=True,
                        check=False,
                    ).stdout.strip()
                    if mirror_count != expected_count:
                        raise RuntimeError(
                            f"SHA-1 mirror commit count mismatch for detached HEAD: expected {expected_count}, got {mirror_count}"
                        )

        version_json = repo_root / "version.json"
        if version_json.is_file():
            mirror_vj = mirror_dir / "version.json"
            existed_in_commit = mirror_vj.is_file()
            shutil.copy2(version_json, mirror_vj)
            status = run_git(mirror_dir, "status", "--porcelain", "version.json").stdout.strip()
            if status:
                run_git(mirror_dir, "add", "version.json")
                has_head = (
                    subprocess.run(
                        ["git", "-C", str(mirror_dir), "rev-parse", "--verify", "HEAD"],
                        capture_output=True,
                        check=False,
                    ).returncode
                    == 0
                )
                if has_head or existed_in_commit:
                    run_git(mirror_dir, "commit", "--amend", "--no-edit", "-q")
                else:
                    run_git(mirror_dir, "commit", "-m", "Add version.json", "-q")

        stamp_file.write_text(wanted_stamp, encoding="utf-8")
        return mirror_dir


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    mirror = ensure_sha1_mirror(repo_root)
    print(mirror)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
