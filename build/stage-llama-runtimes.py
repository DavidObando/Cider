#!/usr/bin/env python3
"""Download, verify, and stage official llama.cpp v0.9.0 (b12110) shared libraries per RID.

Every archive is an official ggml-org/llama.cpp release asset, pinned by SHA-256 below and checked
after download and on every cache hit. GitHub does not publish digests for these assets, so the pins
were recorded from the first download (trust on first download) and guard against any later change.

linux-x64 and win-x64 are staged from the Vulkan builds. Their core libraries (libllama, libggml,
libggml-base, the CPU variants, libggml-rpc) are byte-identical to the CPU-only builds of the same
release; the Vulkan archives add one backend module (libggml-vulkan.so / ggml-vulkan.dll) that ggml
loads at runtime only when a Vulkan loader is installed, and skips otherwise.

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
    "linux-x64": f"llama-{LLAMA_RELEASE_TAG}-bin-ubuntu-vulkan-x64.tar.gz",
    "win-arm64": f"llama-{LLAMA_RELEASE_TAG}-bin-win-cpu-arm64.zip",
    "win-x64": f"llama-{LLAMA_RELEASE_TAG}-bin-win-vulkan-x64.zip",
}

ARCHIVE_SHA256: dict[str, str] = {
    f"llama-{LLAMA_RELEASE_TAG}-bin-macos-arm64.tar.gz": "4f5b8de12e0b9516658ca6a5764c6ffb3d7c659c3dd538556b1413c7b4050662",
    f"llama-{LLAMA_RELEASE_TAG}-bin-macos-x64.tar.gz": "c8094268b6bf62f4998f0e45656fd9f5e2d4afb6b1cd0044d761db64be1dd47d",
    f"llama-{LLAMA_RELEASE_TAG}-bin-ubuntu-arm64.tar.gz": "4758b51335e37b4346251f2687d64841ff1c07ecb27fc46323945bb2ec9c44d2",
    f"llama-{LLAMA_RELEASE_TAG}-bin-ubuntu-vulkan-x64.tar.gz": "a5d741940956ec62e8783aee7e5a4c7c761af867d6f027c3277a51e1a3ac59b0",
    f"llama-{LLAMA_RELEASE_TAG}-bin-win-cpu-arm64.zip": "f8d20fb07d0b499988ced8963afcd5ded2d2cdd9983b757fbc7e51c4abd722e8",
    f"llama-{LLAMA_RELEASE_TAG}-bin-win-vulkan-x64.zip": "9732a5e48887ca54d0bfe4af4324dc85fd56cd8cda19b52df3542fa6ebe6874f",
}

# Files each RID must stage. Checked after extraction so a changed archive layout fails the pack
# instead of producing a package that cannot load a backend.
REQUIRED_FILES: dict[str, tuple[str, ...]] = {
    "osx-arm64": ("libllama.0.dylib", "libggml.0.dylib", "libggml-base.0.dylib", "libggml-cpu.0.dylib", "libggml-metal.0.dylib"),
    "osx-x64": ("libllama.0.dylib", "libggml.0.dylib", "libggml-base.0.dylib", "libggml-cpu.0.dylib"),
    "linux-arm64": ("libllama.so.0", "libggml.so.0", "libggml-base.so.0"),
    "linux-x64": ("libllama.so.0", "libggml.so.0", "libggml-base.so.0", "libggml-cpu-x64.so", "libggml-vulkan.so"),
    "win-arm64": ("llama.dll", "ggml.dll", "ggml-base.dll", "ggml-cpu.dll"),
    "win-x64": ("llama.dll", "ggml.dll", "ggml-base.dll", "ggml-cpu-x64.dll", "ggml-vulkan.dll"),
}


def default_cache_dir() -> Path:
    env_dir = os.environ.get("CIDER_LLAMA_CACHE_DIR", "")
    if env_dir:
        return Path(env_dir)
    return Path.home() / ".cache" / "cider-llama-runtimes" / LLAMA_RELEASE_TAG


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_archive(rid: str, cache_dir: Path) -> Path:
    archive_name = RID_ARCHIVES[rid]
    expected = ARCHIVE_SHA256[archive_name]
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached_path = cache_dir / archive_name
    if cached_path.is_file():
        if sha256_of(cached_path) == expected:
            return cached_path
        print(f"warning: cached {cached_path} does not match its pinned SHA-256; downloading it again", file=sys.stderr)
        cached_path.unlink()

    url = f"{BASE_URL}/{archive_name}"
    tmp_path = cache_dir / f"{archive_name}.tmp.{os.getpid()}"
    for attempt in range(1, 4):
        try:
            with urllib.request.urlopen(url, timeout=120) as resp, tmp_path.open("wb") as out:
                shutil.copyfileobj(resp, out, 1 << 20)
            actual = sha256_of(tmp_path)
            if actual != expected:
                tmp_path.unlink(missing_ok=True)
                # A mismatch is not a transient failure: never retry or stage an unverified archive.
                raise ValueError(f"SHA-256 mismatch for {url}: expected {expected}, got {actual}")
            os.replace(tmp_path, cached_path)
            return cached_path
        except ValueError:
            raise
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
            "libggml-vulkan.so": "libggml-vulkan.so",
        }
        if filename in mapping:
            return mapping[filename]
        if filename.startswith("libggml-cpu") and filename.endswith(".so"):
            return filename
        return None

    if rid.startswith("win-"):
        exact = {"llama.dll", "ggml.dll", "ggml-base.dll", "ggml-rpc.dll", "ggml-vulkan.dll", "libomp.dll"}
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
    missing = [name for name in REQUIRED_FILES[rid] if not (rid_dir / name).is_file()]
    if missing:
        raise RuntimeError(f"{archive_path.name} did not provide {', '.join(missing)} for RID '{rid}'")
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
