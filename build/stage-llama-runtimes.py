#!/usr/bin/env python3
"""Download, verify, and stage official llama.cpp v0.9.0 (b12110) shared libraries per RID.

Used by src/Cider.Native.Runtime/Cider.Native.Runtime.gsproj when packing the six
Cider.Native.Runtime.<rid> NuGet packages:
  - linux-x64
  - linux-arm64
  - win-x64
  - win-arm64
  - osx-x64
  - osx-arm64
"""

from __future__ import annotations

import argparse
import hashlib
import io
import os
import shutil
import stat
import sys
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path

LLAMA_RELEASE_TAG = "b12110"
BASE_URL = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_RELEASE_TAG}"

RIDS = ("linux-x64", "linux-arm64", "win-x64", "win-arm64", "osx-x64", "osx-arm64")

RID_ARCHIVES: dict[str, str] = {
    "osx-arm64": f"llama-{LLAMA_RELEASE_TAG}-bin-macos-arm64.tar.gz",
    "osx-x64": f"llama-{LLAMA_RELEASE_TAG}-bin-macos-x64.tar.gz",
    "linux-arm64": f"llama-{LLAMA_RELEASE_TAG}-bin-ubuntu-arm64.tar.gz",
    "linux-x64": f"llama-{LLAMA_RELEASE_TAG}-bin-ubuntu-x64.tar.gz",
    "win-arm64": f"llama-{LLAMA_RELEASE_TAG}-bin-win-cpu-arm64.zip",
    "win-x64": f"llama-{LLAMA_RELEASE_TAG}-bin-win-cpu-x64.zip",
}


def default_cache_dir() -> Path:
    env_dir = os.environ.get("CIDER_LLAMA_CACHE_DIR", "")
    if env_dir:
        return Path(env_dir)
    return Path.home() / ".cache" / "cider-llama-runtimes" / LLAMA_RELEASE_TAG


def download_archive(rid: str, cache_dir: Path) -> Path:
    archive_name = RID_ARCHIVES[rid]
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached_path = cache_dir / archive_name
    if cached_path.is_file() and cached_path.stat().st_size > 100_000:
        return cached_path

    url = f"{BASE_URL}/{archive_name}"
    tmp_path = cache_dir / f"{archive_name}.tmp.{os.getpid()}"
    for attempt in range(1, 4):
        try:
            with urllib.request.urlopen(url, timeout=120) as resp:
                data = resp.read()
            tmp_path.write_bytes(data)
            os.replace(tmp_path, cached_path)
            return cached_path
        except Exception as exc:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            if attempt == 3:
                raise RuntimeError(f"Failed to download {url}: {exc}") from exc
            time.sleep(3 * attempt)
    return cached_path


def is_wanted_library(rid: str, filename: str) -> str | None:
    """Return the canonical destination filename in runtimes/<rid>/native/, or None if not part of the runtime set."""
    if rid.startswith("osx-"):
        # Materialize the versioned dylibs under their @rpath SONAMEs (*.0.dylib)
        mapping = {
            "libllama.0.9.0.dylib": "libllama.0.dylib",
            "libggml.0.29.0.dylib": "libggml.0.dylib",
            "libggml-base.0.29.0.dylib": "libggml-base.0.dylib",
            "libggml-cpu.0.29.0.dylib": "libggml-cpu.0.dylib",
            "libggml-blas.0.29.0.dylib": "libggml-blas.0.dylib",
            "libggml-metal.0.29.0.dylib": "libggml-metal.0.dylib",
            "libggml-rpc.0.29.0.dylib": "libggml-rpc.0.dylib",
        }
        return mapping.get(filename)

    if rid.startswith("linux-"):
        mapping = {
            "libllama.so.0.9.0": "libllama.so.0",
            "libggml.so.0.29.0": "libggml.so.0",
            "libggml-base.so.0.29.0": "libggml-base.so.0",
            "libggml-rpc.so": "libggml-rpc.so",
        }
        if filename in mapping:
            return mapping[filename]
        if filename.startswith("libggml-cpu") and filename.endswith(".so"):
            return filename
        return None

    if rid.startswith("win-"):
        exact = {"llama.dll", "ggml.dll", "ggml-base.dll", "ggml-rpc.dll", "libomp.dll"}
        if filename in exact:
            return filename
        if filename.startswith("ggml-cpu") and filename.endswith(".dll"):
            return filename
        return None

    return None


def stage_rid(rid: str, output_dir: Path, cache_dir: Path) -> list[Path]:
    if rid not in RID_ARCHIVES:
        raise ValueError(f"Unsupported RID '{rid}'. Expected one of {RIDS}")

    archive_path = download_archive(rid, cache_dir)
    rid_dir = output_dir / rid
    if rid_dir.exists():
        shutil.rmtree(rid_dir)
    rid_dir.mkdir(parents=True, exist_ok=True)

    staged: list[Path] = []
    if archive_path.name.endswith(".tar.gz"):
        with tarfile.open(archive_path, mode="r:gz") as tf:
            for member in tf.getmembers():
                if not member.isfile() or member.issym():
                    continue
                base_name = Path(member.name).name
                dest_name = is_wanted_library(rid, base_name)
                if dest_name is None:
                    continue
                extracted = tf.extractfile(member)
                if extracted is None:
                    continue
                dest_path = rid_dir / dest_name
                dest_path.write_bytes(extracted.read())
                dest_path.chmod(dest_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
                staged.append(dest_path)
    else:
        with zipfile.ZipFile(archive_path) as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                base_name = Path(info.filename).name
                dest_name = is_wanted_library(rid, base_name)
                if dest_name is None:
                    continue
                dest_path = rid_dir / dest_name
                dest_path.write_bytes(zf.read(info))
                staged.append(dest_path)

    if not staged:
        raise RuntimeError(f"No runtime libraries were extracted for RID '{rid}' from {archive_path}")
    return sorted(staged)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rid", help="Single RID to stage, or 'all' for all 6 RIDs", default="all")
    parser.add_argument("--output", type=Path, required=True, help="Root output directory (creates <output>/<rid>/)")
    parser.add_argument("--cache-dir", type=Path, default=default_cache_dir())
    args = parser.parse_args()

    target_rids = RIDS if args.rid == "all" else (args.rid,)
    for rid in target_rids:
        files = stage_rid(rid, args.output, args.cache_dir)
        total_mb = sum(f.stat().st_size for f in files) / (1024 * 1024)
        print(f"Staged {len(files)} native library files for {rid} ({total_mb:.2f} MB) -> {args.output / rid}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
