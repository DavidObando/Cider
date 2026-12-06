#!/usr/bin/env python3
"""Download, verify, and stage official llama.cpp v1.1.1 (b12977) shared libraries per RID.

Every prebuilt archive is an official ggml-org/llama.cpp release asset, pinned by SHA-256 below and
checked after download and on every cache hit. GitHub does not publish digests for these assets, so
the pins were recorded from the first download (trust on first download) and guard against any later
change.

linux-x64 and win-x64 are staged from the Vulkan builds. Their core libraries (libllama, libggml,
libggml-base, the CPU variants, libggml-rpc) are byte-identical to the CPU-only builds of the same
release; the Vulkan archives add one backend module (libggml-vulkan.so / ggml-vulkan.dll) that ggml
loads at runtime only when a Vulkan loader is installed, and skips otherwise.

Upstream llama.cpp b12977 does not publish prebuilt linux-musl archives, so linux-musl-x64 and
linux-musl-arm64 are built deterministically from the pinned official b12977 source tarball inside
alpine:3.21 (clang + lld, GGML_BACKEND_DL=ON, GGML_CPU_ALL_VARIANTS=ON, GGML_OPENMP=OFF so stock
mcr.microsoft.com/dotnet/runtime:10.0-alpine requires zero extra apk packages) and cached under
~/.cache/cider-llama-runtimes/b12977/ (or CIDER_LLAMA_CACHE_DIR).

Used by src/Cider.Native.Runtime/Cider.Native.Runtime.gsproj when packing the eight
Cider.Native.Runtime.<rid> NuGet packages:
  - linux-x64
  - linux-arm64
  - linux-musl-x64
  - linux-musl-arm64
  - win-x64
  - win-arm64
  - osx-x64
  - osx-arm64
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import os
import platform
import shutil
import stat
import subprocess
import sys
import tarfile
import time
import urllib.request
import uuid
import zipfile
from pathlib import Path

LLAMA_RELEASE_TAG = "b12977"
LLAMA_SOURCE_COMMIT = "1579b0254"
BASE_URL = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_RELEASE_TAG}"
SOURCE_ARCHIVE_NAME = f"llama-cpp-{LLAMA_RELEASE_TAG}-src.tar.gz"
SOURCE_ARCHIVE_URL = f"https://github.com/ggml-org/llama.cpp/archive/refs/tags/{LLAMA_RELEASE_TAG}.tar.gz"
SOURCE_ARCHIVE_SHA256 = "1c4ba891dd2411e1f09cf1b3c914439a272a0aaffd13f7314a1e1aea1b1e2f8d"

ALPINE_BUILDER_IMAGE = "alpine:3.21"
MUSL_BUILD_TAG = "alpine3.21-clang-noomp-v2"

RIDS = (
    "linux-x64",
    "linux-arm64",
    "linux-musl-x64",
    "linux-musl-arm64",
    "win-x64",
    "win-arm64",
    "osx-x64",
    "osx-arm64",
)
MUSL_RIDS = ("linux-musl-x64", "linux-musl-arm64")

RID_ARCHIVES: dict[str, str] = {
    "osx-arm64": f"llama-{LLAMA_RELEASE_TAG}-bin-macos-arm64.tar.gz",
    "osx-x64": f"llama-{LLAMA_RELEASE_TAG}-bin-macos-x64.tar.gz",
    "linux-arm64": f"llama-{LLAMA_RELEASE_TAG}-bin-ubuntu-arm64.tar.gz",
    "linux-x64": f"llama-{LLAMA_RELEASE_TAG}-bin-ubuntu-vulkan-x64.tar.gz",
    "linux-musl-x64": f"llama-{LLAMA_RELEASE_TAG}-bin-{MUSL_BUILD_TAG}-linux-musl-x64.tar.gz",
    "linux-musl-arm64": f"llama-{LLAMA_RELEASE_TAG}-bin-{MUSL_BUILD_TAG}-linux-musl-arm64.tar.gz",
    "win-arm64": f"llama-{LLAMA_RELEASE_TAG}-bin-win-cpu-arm64.zip",
    "win-x64": f"llama-{LLAMA_RELEASE_TAG}-bin-win-vulkan-x64.zip",
}

ARCHIVE_SHA256: dict[str, str] = {
    f"llama-{LLAMA_RELEASE_TAG}-bin-macos-arm64.tar.gz": "3eca6041c3a4e1a42c56136c34b88c55f5dc52028b8947f3e688548de1d7b1c9",
    f"llama-{LLAMA_RELEASE_TAG}-bin-macos-x64.tar.gz": "3c8fd1a9910907f13bb47481499222bad2ad47d23772347cb1c16663ace83a0f",
    f"llama-{LLAMA_RELEASE_TAG}-bin-ubuntu-arm64.tar.gz": "529eec8ca95e3efda5bfe0adc5d9b14ea034dfeb43d6916028f75e74aa071b8d",
    f"llama-{LLAMA_RELEASE_TAG}-bin-ubuntu-vulkan-x64.tar.gz": "0c594d3959fc30b3bec61f7a6a488552bc78d97f3793ebd9e96400a4c168381a",
    f"llama-{LLAMA_RELEASE_TAG}-bin-win-cpu-arm64.zip": "623c2062368a14660c16d837c6b9c71e36981f21ed0bb80e226ac631552f0782",
    f"llama-{LLAMA_RELEASE_TAG}-bin-win-vulkan-x64.zip": "7eb25d19b6279242eadcd6bca45a1ffb2660b7de7fe074014ae6e2dc739c511f",
}

# Files each RID must stage. Checked after extraction so a changed archive layout fails the pack
# instead of producing a package that cannot load a backend.
REQUIRED_FILES: dict[str, tuple[str, ...]] = {
    "osx-arm64": ("libllama.1.dylib", "libggml.1.dylib", "libggml-base.1.dylib", "libggml-cpu.1.dylib", "libggml-metal.1.dylib"),
    "osx-x64": ("libllama.1.dylib", "libggml.1.dylib", "libggml-base.1.dylib", "libggml-cpu.1.dylib"),
    "linux-arm64": ("libllama.so.1", "libggml.so.1", "libggml-base.so.1"),
    "linux-x64": ("libllama.so.1", "libggml.so.1", "libggml-base.so.1", "libggml-cpu-x64.so", "libggml-vulkan.so"),
    "linux-musl-x64": ("libllama.so.1", "libggml.so.1", "libggml-base.so.1", "libggml-cpu-x64.so"),
    "linux-musl-arm64": ("libllama.so.1", "libggml.so.1", "libggml-base.so.1", "libggml-cpu-armv8.0_1.so"),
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


@contextlib.contextmanager
def cache_lock(cache_dir: Path):
    """Serialize cache downloads and Docker musl builds across concurrent MSBuild/pack processes."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    lock_path = cache_dir / ".build-cache.lock"
    with lock_path.open("a+b") as lock_file:
        if os.name == "nt":
            import msvcrt

            if lock_path.stat().st_size == 0:
                lock_file.write(b"\0")
                lock_file.flush()
            lock_file.seek(0)
            while True:
                try:
                    msvcrt.locking(lock_file.fileno(), msvcrt.LK_LOCK, 1)
                    break
                except OSError:
                    time.sleep(0.2)
            try:
                yield
            finally:
                lock_file.seek(0)
                msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def download_verified_file(url: str, cached_path: Path, expected_sha256: str) -> Path:
    cached_path.parent.mkdir(parents=True, exist_ok=True)
    if cached_path.is_file() and sha256_of(cached_path) == expected_sha256:
        return cached_path

    with cache_lock(cached_path.parent):
        if cached_path.is_file():
            if sha256_of(cached_path) == expected_sha256:
                return cached_path
            print(f"warning: cached {cached_path} does not match its pinned SHA-256; downloading it again", file=sys.stderr)
            cached_path.unlink()

        tmp_path = cached_path.parent / f"{cached_path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}"
        for attempt in range(1, 4):
            try:
                with urllib.request.urlopen(url, timeout=120) as resp, tmp_path.open("wb") as out:
                    shutil.copyfileobj(resp, out, 1 << 20)
                actual = sha256_of(tmp_path)
                if actual != expected_sha256:
                    tmp_path.unlink(missing_ok=True)
                    # A mismatch is not a transient failure: never retry or stage an unverified archive.
                    raise ValueError(f"SHA-256 mismatch for {url}: expected {expected_sha256}, got {actual}")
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


def download_source_archive(cache_dir: Path) -> Path:
    return download_verified_file(SOURCE_ARCHIVE_URL, cache_dir / SOURCE_ARCHIVE_NAME, SOURCE_ARCHIVE_SHA256)


def build_musl_archives_in_docker(rids: tuple[str, ...], cache_dir: Path) -> None:
    """Build one or both linux-musl-* archives from the pinned b12977 source tarball in alpine:3.21."""
    if all((cache_dir / RID_ARCHIVES[rid]).is_file() for rid in rids):
        return

    with cache_lock(cache_dir):
        missing = [rid for rid in rids if not (cache_dir / RID_ARCHIVES[rid]).is_file()]
        if not missing:
            return

        docker = shutil.which("docker")
        if not docker:
            raise RuntimeError(
                f"Cannot build {', '.join(missing)} because 'docker' is not on PATH and no cached musl archive "
                f"was found in {cache_dir}. Install Docker or pre-populate CIDER_LLAMA_CACHE_DIR."
            )

        # Acquire source archive while holding cache_lock (fast path if already cached; avoids recursive lock).
        source_path = cache_dir / SOURCE_ARCHIVE_NAME
        if not (source_path.is_file() and sha256_of(source_path) == SOURCE_ARCHIVE_SHA256):
            tmp_src = cache_dir / f"{SOURCE_ARCHIVE_NAME}.tmp.{os.getpid()}.{uuid.uuid4().hex}"
            for attempt in range(1, 4):
                try:
                    with urllib.request.urlopen(SOURCE_ARCHIVE_URL, timeout=120) as resp, tmp_src.open("wb") as out:
                        shutil.copyfileobj(resp, out, 1 << 20)
                    actual = sha256_of(tmp_src)
                    if actual != SOURCE_ARCHIVE_SHA256:
                        tmp_src.unlink(missing_ok=True)
                        raise ValueError(
                            f"SHA-256 mismatch for {SOURCE_ARCHIVE_URL}: expected {SOURCE_ARCHIVE_SHA256}, got {actual}"
                        )
                    os.replace(tmp_src, source_path)
                    break
                except ValueError:
                    raise
                except Exception as exc:
                    if tmp_src.exists():
                        tmp_src.unlink(missing_ok=True)
                    if attempt == 3:
                        raise RuntimeError(f"Failed to download {SOURCE_ARCHIVE_URL}: {exc}") from exc
                    time.sleep(3 * attempt)

        rids_arg = " ".join(missing)
        uid = os.getuid() if hasattr(os, "getuid") else 0
        gid = os.getgid() if hasattr(os, "getgid") else 0
        run_token = uuid.uuid4().hex

        script = f"""set -eu
apk add --no-cache clang lld llvm cmake ninja tar gzip musl-dev libstdc++-dev libgcc linux-headers alpine-keys
mkdir -p /work/src
tar -xzf /cache/{SOURCE_ARCHIVE_NAME} -C /work/src --strip-components=1

host_arch="$(uname -m)"

build_one() {{
    rid="$1"
    archive_name="$2"
    if [ "$rid" = "linux-musl-x64" ]; then
        target_arch="x86_64"
        expected_machine="X86-64"
        expected_musl="libc.musl-x86_64.so.1"
    elif [ "$rid" = "linux-musl-arm64" ]; then
        target_arch="aarch64"
        expected_machine="AArch64"
        expected_musl="libc.musl-aarch64.so.1"
    else
        echo "Unsupported musl RID: $rid" >&2
        exit 1
    fi

    build_dir="/work/build-$rid"
    stage_dir="/work/stage-$rid/llama-{LLAMA_RELEASE_TAG}"
    mkdir -p "$build_dir" "$stage_dir"

    cmake_extra=""
    if [ "$target_arch" = "$host_arch" ]; then
        cmake_extra="-DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_EXE_LINKER_FLAGS_INIT=-fuse-ld=lld -DCMAKE_SHARED_LINKER_FLAGS_INIT=-fuse-ld=lld -DCMAKE_MODULE_LINKER_FLAGS_INIT=-fuse-ld=lld"
    else
        sysroot="/work/sysroot-$target_arch"
        if [ ! -d "$sysroot/usr/include" ]; then
            mkdir -p "$sysroot/etc/apk/keys"
            cp /etc/apk/repositories "$sysroot/etc/apk/repositories"
            cp "/usr/share/apk/keys/$target_arch/"* "$sysroot/etc/apk/keys/"
            apk --arch "$target_arch" --root "$sysroot" --initdb --no-scripts --no-cache add \
                musl-dev libstdc++-dev libgcc gcc linux-headers
        fi
        toolchain="/work/toolchain-$target_arch.cmake"
        cat > "$toolchain" <<EOF
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR $target_arch)
set(CMAKE_SYSROOT $sysroot)
set(CMAKE_C_COMPILER clang)
set(CMAKE_CXX_COMPILER clang++)
set(CMAKE_C_COMPILER_TARGET $target_arch-alpine-linux-musl)
set(CMAKE_CXX_COMPILER_TARGET $target_arch-alpine-linux-musl)
set(CMAKE_C_FLAGS_INIT "--gcc-toolchain=$sysroot/usr")
set(CMAKE_CXX_FLAGS_INIT "--gcc-toolchain=$sysroot/usr")
set(CMAKE_EXE_LINKER_FLAGS_INIT "-fuse-ld=lld --gcc-toolchain=$sysroot/usr")
set(CMAKE_SHARED_LINKER_FLAGS_INIT "-fuse-ld=lld --gcc-toolchain=$sysroot/usr")
set(CMAKE_MODULE_LINKER_FLAGS_INIT "-fuse-ld=lld --gcc-toolchain=$sysroot/usr")
set(CMAKE_FIND_ROOT_PATH $sysroot)
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
EOF
        cmake_extra="-DCMAKE_TOOLCHAIN_FILE=$toolchain"
    fi

    echo "Building $rid (target=$target_arch, host=$host_arch)..."
    # The verified source tarball has no Git metadata; preserve its pinned commit.
    # shellcheck disable=SC2086
    cmake -S /work/src -B "$build_dir" -G Ninja \
        $cmake_extra \
        -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_SHARED_LIBS=ON \
        -DGIT_EXE= \
        -DLLAMA_BUILD_COMMIT={LLAMA_SOURCE_COMMIT} \
        -DGGML_BACKEND_DL=ON \
        -DGGML_NATIVE=OFF \
        -DGGML_CPU_ALL_VARIANTS=ON \
        -DGGML_OPENMP=OFF \
        -DGGML_CCACHE=OFF \
        -DLLAMA_BUILD_COMMON=OFF \
        -DLLAMA_BUILD_TESTS=OFF \
        -DLLAMA_BUILD_EXAMPLES=OFF \
        -DLLAMA_BUILD_SERVER=OFF \
        -DLLAMA_BUILD_TOOLS=OFF \
        -DLLAMA_BUILD_APP=OFF \
        -DLLAMA_OPENSSL=OFF \
        -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON \
        -DCMAKE_INSTALL_RPATH='$ORIGIN'
    cmake --build "$build_dir" -j"$(nproc)"

    cp -L "$build_dir/bin/libllama.so.1" "$stage_dir/libllama.so.1.1.1"
    cp -L "$build_dir/bin/libggml.so.1" "$stage_dir/libggml.so.1.2.0"
    cp -L "$build_dir/bin/libggml-base.so.1" "$stage_dir/libggml-base.so.1.2.0"
    for f in "$build_dir/bin"/libggml-cpu*.so; do
        cp -L "$f" "$stage_dir/$(basename "$f")"
    done
    llvm-strip --strip-unneeded "$stage_dir"/*.so*

    # Verify ELF target machine, musl linkage, and absence of glibc/libgomp dependencies.
    for lib in "$stage_dir"/*.so*; do
        if ! llvm-readelf -h "$lib" | grep -q "$expected_machine"; then
            echo "ERROR: $lib does not match expected ELF machine $expected_machine" >&2
            exit 1
        fi
        needed="$(llvm-readelf -d "$lib" | grep '(NEEDED)' || true)"
        if ! printf '%s\n' "$needed" | grep -q "$expected_musl"; then
            echo "ERROR: $lib is missing expected musl dependency $expected_musl" >&2
            printf '%s\n' "$needed" >&2
            exit 1
        fi
        if printf '%s\n' "$needed" | grep -qE 'libc\\.so\\.6|libgomp\\.so'; then
            echo "ERROR: $lib has forbidden glibc or libgomp dependency:" >&2
            printf '%s\n' "$needed" >&2
            exit 1
        fi
    done

    tmp_archive="/cache/$archive_name.tmp.{run_token}"
    tar --sort=name --mtime='UTC 2026-01-01' --owner=0 --group=0 --numeric-owner \
        -czf "$tmp_archive" -C "/work/stage-$rid" "llama-{LLAMA_RELEASE_TAG}"
    if [ "{uid}" != "0" ]; then
        chown "{uid}:{gid}" "$tmp_archive"
    fi
    mv "$tmp_archive" "/cache/$archive_name"
}}

for rid in {rids_arg}; do
    case "$rid" in
        linux-musl-x64) build_one linux-musl-x64 "{RID_ARCHIVES['linux-musl-x64']}" ;;
        linux-musl-arm64) build_one linux-musl-arm64 "{RID_ARCHIVES['linux-musl-arm64']}" ;;
    esac
done
"""

        cmd = [
            docker,
            "run",
            "--rm",
            "-v",
            f"{cache_dir.resolve()}:/cache",
            ALPINE_BUILDER_IMAGE,
            "sh",
            "-c",
            script,
        ]
        print(f"Building {', '.join(missing)} from pinned {source_path.name} in {ALPINE_BUILDER_IMAGE}...")
        subprocess.run(cmd, check=True)


def download_archive(rid: str, cache_dir: Path) -> Path:
    archive_name = RID_ARCHIVES[rid]
    if rid in MUSL_RIDS:
        build_musl_archives_in_docker((rid,), cache_dir)
        return cache_dir / archive_name

    expected = ARCHIVE_SHA256[archive_name]
    url = f"{BASE_URL}/{archive_name}"
    return download_verified_file(url, cache_dir / archive_name, expected)


def is_wanted_library(rid: str, filename: str) -> str | None:
    """Return the canonical destination filename in runtimes/<rid>/native/, or None if not part of the runtime set."""
    if rid.startswith("osx-"):
        # Materialize the versioned dylibs under their @rpath SONAMEs (*.1.dylib)
        mapping = {
            "libllama.1.1.1.dylib": "libllama.1.dylib",
            "libggml.1.2.0.dylib": "libggml.1.dylib",
            "libggml-base.1.2.0.dylib": "libggml-base.1.dylib",
            "libggml-cpu.1.2.0.dylib": "libggml-cpu.1.dylib",
            "libggml-blas.1.2.0.dylib": "libggml-blas.1.dylib",
            "libggml-metal.1.2.0.dylib": "libggml-metal.1.dylib",
            "libggml-rpc.1.2.0.dylib": "libggml-rpc.1.dylib",
        }
        return mapping.get(filename)

    if rid.startswith("linux-"):
        mapping = {
            "libllama.so.1.1.1": "libllama.so.1",
            "libggml.so.1.2.0": "libggml.so.1",
            "libggml-base.so.1.2.0": "libggml-base.so.1",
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
    parser.add_argument("--rid", help="Single RID to stage, or 'all' for all 8 RIDs", default="all")
    parser.add_argument("--output", type=Path, required=True, help="Root output directory (creates <output>/<rid>/)")
    parser.add_argument("--cache-dir", type=Path, default=default_cache_dir())
    args = parser.parse_args()

    target_rids = RIDS if args.rid == "all" else (args.rid,)
    musl_targets = tuple(rid for rid in target_rids if rid in MUSL_RIDS)
    if musl_targets:
        build_musl_archives_in_docker(musl_targets, args.cache_dir)

    for rid in target_rids:
        files = stage_rid(rid, args.output, args.cache_dir)
        total_mb = sum(f.stat().st_size for f in files) / (1024 * 1024)
        print(f"Staged {len(files)} native library files for {rid} ({total_mb:.2f} MB) -> {args.output / rid}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
