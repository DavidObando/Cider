#!/usr/bin/env python3
"""Release publish helper for the tag run in .github/workflows/build.yml (modeled after DavidObando/gsharp).

Commands:
  tag-kind <ref name>             print release, prerelease or none.
  verify                          check the packages (and, with --tag, the tag version match) before a push.
  nuget-push                      push Cider packages to nuget.org in dependency order, primary package then symbol package.
  finalize                        check nuget.org and GitHub release assets, then un-draft the GitHub release.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

RIDS = (
    "linux-x64",
    "linux-arm64",
    "linux-musl-x64",
    "linux-musl-arm64",
    "win-x64",
    "win-arm64",
    "osx-arm64",
)
RUNTIME_PACKAGES = tuple(f"Cider.Native.Runtime.{rid}" for rid in RIDS)
# Dependency order: Cider.NET first, then Cider.Native (depends on Cider.NET and restores Cider.Native.Runtime.<rid>), then Cider.Server (tool).
SDK_PACKAGES = ("Cider.NET", "Cider.Native", "Cider.Server")
PACKAGES = (*RUNTIME_PACKAGES, *SDK_PACKAGES)
SYMBOL_PACKAGES = ("Cider.NET", "Cider.Native", "Cider.Server")


def load_required_runtime_files() -> dict[str, tuple[str, ...]]:
    """The per-RID file list stage-llama-runtimes.py enforces, so verify and staging cannot drift."""
    path = Path(__file__).with_name("stage-llama-runtimes.py")
    spec = importlib.util.spec_from_file_location("stage_llama_runtimes", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.REQUIRED_FILES


REQUIRED_RUNTIME_FILES = load_required_runtime_files()
NUGET_SOURCE = "https://api.nuget.org/v3/index.json"
FLAT_CONTAINER = "https://api.nuget.org/v3-flatcontainer"

NUMBER = r"(?:0|[1-9][0-9]*)"
CORE = rf"{NUMBER}\.{NUMBER}\.{NUMBER}"
PRERELEASE_IDENTIFIER = rf"(?:{NUMBER}|[0-9A-Za-z-]*[A-Za-z-][0-9A-Za-z-]*)"
TAG_PATTERN = re.compile(rf"v(?P<core>{CORE})(?:-(?P<pre>{PRERELEASE_IDENTIFIER}(?:\.{PRERELEASE_IDENTIFIER})*))?")
PACKAGE_FILE = re.compile(
    rf"^(?P<id>{'|'.join(map(re.escape, PACKAGES))})\."
    r"(?P<version>[0-9]+\.[0-9]+\.[0-9]+(?:-[0-9A-Za-z.-]+)?)\.(?P<ext>nupkg|snupkg)$"
)


def local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def tag_kind(ref_name: str) -> str:
    """release for v<core>, prerelease for v<core>-<SemVer prerelease>, none for everything else."""
    match = TAG_PATTERN.fullmatch(ref_name)
    if match is None:
        return "none"
    return "prerelease" if match.group("pre") else "release"


def tag_core(tag: str) -> str:
    match = TAG_PATTERN.fullmatch(tag)
    if match is None:
        raise ValueError(f"not a release tag: {tag}")
    return match.group("core")


def list_packages(nupkgs: Path) -> tuple[dict[str, list[str]], dict[str, list[str]], list[str]]:
    """Return {id: [versions]} for .nupkg and .snupkg files, and the names that match neither."""
    primary: dict[str, list[str]] = {}
    symbols: dict[str, list[str]] = {}
    unknown: list[str] = []
    for path in sorted(nupkgs.iterdir()):
        if path.name.startswith("."):
            continue
        match = PACKAGE_FILE.match(path.name)
        if not match:
            unknown.append(path.name)
            continue
        target = primary if match.group("ext") == "nupkg" else symbols
        target.setdefault(match.group("id"), []).append(match.group("version"))
    return primary, symbols, unknown


def check_package_metadata(nupkg: Path, package_id: str, version: str) -> list[str]:
    """Check the filename identity and required publication metadata (MIT license, projectUrl, repository, readme, LICENSE)."""
    try:
        with zipfile.ZipFile(nupkg) as archive:
            entries = set(archive.namelist())
            nuspecs = [name for name in entries if "/" not in name and name.endswith(".nuspec")]
            if len(nuspecs) != 1:
                return [f"{nupkg.name}: expected one .nuspec at the package root, found {len(nuspecs)}"]
            metadata = ET.fromstring(archive.read(nuspecs[0])).findall("{*}metadata")
    except (OSError, zipfile.BadZipFile, ET.ParseError, RuntimeError, LookupError, ValueError) as error:
        return [f"{nupkg.name}: cannot read the .nuspec: {error}"]
    if len(metadata) != 1:
        return [f"{nupkg.name}: expected one metadata element in the .nuspec, found {len(metadata)}"]

    errors: list[str] = []
    for field, expected in (("id", package_id), ("version", version)):
        elements = metadata[0].findall(f"{{*}}{field}")
        actual = (elements[0].text or "").strip() if len(elements) == 1 else ""
        if not actual:
            errors.append(f"{nupkg.name}: expected one nonempty <{field}> in the .nuspec")
        elif actual != expected:
            errors.append(f"{nupkg.name}: <{field}> is {actual!r}, expected {expected!r}")

    values = {local(element.tag): element for element in metadata[0]}
    lic_el = values.get("license")
    lic_text = (lic_el.text or "").strip() if lic_el is not None else ""
    lic_type = lic_el.get("type", "") if lic_el is not None else ""
    if lic_type != "expression" or lic_text != "MIT":
        errors.append(f"{nupkg.name}: expected <license type=\"expression\">MIT</license>, found type={lic_type!r} value={lic_text!r}")

    for field in ("projectUrl", "readme", "authors", "description"):
        element = values.get(field)
        text = (element.text or "").strip() if element is not None else ""
        if not text:
            errors.append(f"{nupkg.name}: the .nuspec has no <{field}>")
        elif field == "readme" and text.replace("\\", "/") not in entries:
            errors.append(f"{nupkg.name}: <{field}> names {text}, which is not in the package")

    if "repository" not in values:
        errors.append(f"{nupkg.name}: the .nuspec has no <repository>")
    if "LICENSE" not in entries:
        errors.append(f"{nupkg.name}: missing LICENSE file at the package root")

    if package_id.startswith("Cider.Native.Runtime."):
        rid = package_id.removeprefix("Cider.Native.Runtime.")
        prefix = f"runtimes/{rid}/native/"
        native_entries = [e for e in entries if e.startswith(prefix) and not e.endswith("/")]
        if not native_entries:
            errors.append(f"{nupkg.name}: contains no native libraries under {prefix}")
        for required in REQUIRED_RUNTIME_FILES.get(rid, ()):
            if prefix + required not in entries:
                errors.append(f"{nupkg.name}: missing {prefix}{required}")

    if package_id == "Cider.Server":
        runtime_root = "tools/net10.0/any/runtimes/"
        bundled_rids = {
            e.removeprefix(runtime_root).split("/")[0]
            for e in entries
            if e.startswith(runtime_root) and "/native/" in e
        }
        for rid in sorted(bundled_rids - set(RIDS)):
            errors.append(f"{nupkg.name}: unexpected bundled native runtime {rid}")
        for rid in RIDS:
            prefix = f"{runtime_root}{rid}/native/"
            for required in REQUIRED_RUNTIME_FILES[rid]:
                if prefix + required not in entries:
                    errors.append(f"{nupkg.name}: missing bundled native runtime {prefix}{required}")

    return errors


def check_native_props(native_file: Path, version: str) -> list[str]:
    """Cider.Native restores Cider.Native.Runtime.<rid> with PackageDownload; verify build/Cider.Native.props."""
    try:
        with zipfile.ZipFile(native_file) as archive:
            text = archive.read("build/Cider.Native.props").decode("utf-8-sig")
    except (zipfile.BadZipFile, KeyError) as error:
        return [f"{native_file.name}: cannot read build/Cider.Native.props: {error}"]
    try:
        root = ET.fromstring(text)
    except ET.ParseError as error:
        return [f"{native_file.name}: build/Cider.Native.props is not valid XML: {error}"]
    rids = root.findtext(".//{*}CiderRuntimePackRuntimeIdentifiers", "").split(";")
    if sorted(rids) != sorted(RIDS):
        return [f"{native_file.name}: build/Cider.Native.props lists {rids}, expected {list(RIDS)}"]
    versions = [
        e.get("Version", "")
        for e in root.iter()
        if local(e.tag) == "PackageDownload" and e.get("Include", "").startswith("Cider.Native.Runtime.")
    ]
    if not versions:
        return [f"{native_file.name}: build/Cider.Native.props has no PackageDownload of Cider.Native.Runtime"]
    return [
        f"{native_file.name}: PackageDownload version {found} is not [$(CiderNativeVersion)] or [{version}]"
        for found in versions
        if found not in ("[$(CiderNativeVersion)]", f"[{version}]")
    ]


def check_server_runtime_payloads(nupkgs: Path, version: str) -> list[str]:
    """Verify that the tool bundles the complete payload of each RID runtime package."""
    errors: list[str] = []
    try:
        with zipfile.ZipFile(nupkgs / f"Cider.Server.{version}.nupkg") as server:
            server_entries = set(server.namelist())
            for rid in RIDS:
                runtime_file = nupkgs / f"Cider.Native.Runtime.{rid}.{version}.nupkg"
                if not runtime_file.is_file():
                    continue
                with zipfile.ZipFile(runtime_file) as runtime:
                    prefix = f"runtimes/{rid}/native/"
                    for entry in runtime.namelist():
                        if not entry.startswith(prefix) or entry.endswith("/"):
                            continue
                        bundled_entry = f"tools/net10.0/any/{entry}"
                        if bundled_entry not in server_entries:
                            errors.append(f"Cider.Server.{version}.nupkg: missing {bundled_entry}")
                        elif server.read(bundled_entry) != runtime.read(entry):
                            errors.append(f"Cider.Server.{version}.nupkg: runtime payload differs at {bundled_entry}")
    except (OSError, zipfile.BadZipFile, RuntimeError, LookupError, ValueError) as error:
        errors.append(f"cannot verify server runtime payloads: {error}")
    return errors


def check_nuget_packages(nupkgs: Path) -> tuple[list[str], str | None]:
    errors: list[str] = []
    if not nupkgs.is_dir():
        return [f"{nupkgs} is not a folder"], None
    primary, symbols, unknown = list_packages(nupkgs)
    errors += [f"unexpected file in {nupkgs}: {name}" for name in unknown]
    want_primary = set(PACKAGES)
    want_symbols = set(SYMBOL_PACKAGES)
    for label, found, wanted in (
        ("package", primary, want_primary),
        ("symbol package", symbols, want_symbols),
    ):
        errors += [f"missing {label}: {name}" for name in sorted(wanted - set(found))]
        errors += [f"unexpected {label}: {name}" for name in sorted(set(found) - wanted)]
        errors += [
            f"{label} {name} appears with versions {sorted(versions)}"
            for name, versions in sorted(found.items())
            if len(versions) > 1
        ]
    for name in sorted(want_primary & set(primary)):
        for found_version in primary[name]:
            errors += check_package_metadata(nupkgs / f"{name}.{found_version}.nupkg", name, found_version)
    versions = {v for found in (primary, symbols) for vs in found.values() for v in vs}
    if len(versions) != 1:
        errors.append(f"the packages carry {len(versions)} versions, expected one: {sorted(versions)}")
        return errors, None
    version = next(iter(versions))
    native_file = nupkgs / f"Cider.Native.{version}.nupkg"
    if native_file.is_file():
        errors += check_native_props(native_file, version)
    if (nupkgs / f"Cider.Server.{version}.nupkg").is_file():
        errors += check_server_runtime_payloads(nupkgs, version)
    return errors, version


def check_tag(nupkgs_version: str | None, tag: str) -> list[str]:
    errors: list[str] = []
    kind = tag_kind(tag)
    if kind == "none":
        return [f"{tag} is not a release tag (v<major>.<minor>.<patch> with an optional SemVer prerelease suffix)"]
    core = tag_core(tag)
    if nupkgs_version is not None:
        if kind == "release" and nupkgs_version != core:
            errors.append(f"tag {tag} needs package version {core}, found {nupkgs_version}")
        if kind == "prerelease" and nupkgs_version != tag.removeprefix("v"):
            errors.append(f"tag {tag} needs package version {tag.removeprefix('v')}, found {nupkgs_version}")
    return errors


def cmd_verify(args: argparse.Namespace) -> int:
    errors, version = check_nuget_packages(args.nupkgs)
    kind = None
    if not args.nuget_only:
        if not args.tag:
            print("verify needs --tag unless --nuget-only is given", file=sys.stderr)
            return 2
        errors += check_tag(version, args.tag)
        kind = tag_kind(args.tag)
    for error in errors:
        print(f"error: {error}", file=sys.stderr)
    if errors:
        return 1
    print(f"verified {len(PACKAGES)} packages and {len(SYMBOL_PACKAGES)} symbol packages at {version}")
    output = os.environ.get("GITHUB_OUTPUT")
    if kind is not None and output:
        with open(output, "a", encoding="utf-8") as handle:
            handle.write(f"version={version}\nprerelease={'true' if kind == 'prerelease' else 'false'}\n")
    return 0


def push_files(nupkgs: Path, group: str) -> list[Path]:
    primary, symbols, _ = list_packages(nupkgs)
    if group == "runtime":
        names = RUNTIME_PACKAGES
    elif group == "sdk":
        names = SDK_PACKAGES
    else:
        names = PACKAGES
    files: list[Path] = []
    for name in names:
        versions = primary.get(name, [])
        if len(versions) != 1:
            raise SystemExit(f"expected exactly one {name} package in {nupkgs}, found {versions}")
        files.append(nupkgs / f"{name}.{versions[0]}.nupkg")
        if name in symbols and name in SYMBOL_PACKAGES:
            files.append(nupkgs / f"{name}.{symbols[name][0]}.snupkg")
    return files


def cmd_nuget_push(args: argparse.Namespace) -> int:
    api_key = os.environ.get(args.api_key_env, "")
    if not api_key:
        print(f"{args.api_key_env} is not set", file=sys.stderr)
        return 1
    files = push_files(args.nupkgs, args.group)
    for path in files:
        command = [
            args.dotnet,
            "nuget",
            "push",
            str(path),
            "--api-key",
            api_key,
            "--source",
            args.source,
            "--skip-duplicate",
        ]
        if path.suffix == ".nupkg":
            command.append("--no-symbols")
        for attempt in range(1, args.attempts + 1):
            if subprocess.run(command, check=False).returncode == 0:
                break
            if attempt == args.attempts:
                print(f"push of {path.name} failed {args.attempts} times", file=sys.stderr)
                return 1
            time.sleep(args.pause)
    print(f"pushed {len(files)} files of group {args.group}")
    return 0


def feed_has(base_url: str, package_id: str, version: str) -> bool:
    lower = package_id.lower()
    url = f"{base_url.rstrip('/')}/{lower}/{version.lower()}/{lower}.nuspec"
    try:
        with urllib.request.urlopen(url, timeout=30) as response:
            return response.status == 200
    except (urllib.error.URLError, TimeoutError):
        return False


def wait_for_feed(base_url: str, version: str, wait_minutes: float) -> list[str]:
    deadline = time.monotonic() + wait_minutes * 60
    while True:
        missing = [p for p in PACKAGES if not feed_has(base_url, p, version)]
        if not missing or time.monotonic() >= deadline:
            return missing
        time.sleep(20)


def expected_assets(version: str) -> list[str]:
    names = [f"{p}.{version}.nupkg" for p in PACKAGES]
    names += [f"{p}.{version}.snupkg" for p in SYMBOL_PACKAGES]
    return sorted(names)


def cmd_finalize(args: argparse.Namespace) -> int:
    rows: list[tuple[str, bool, str]] = []

    def row(name: str, ok: bool, detail: str = "") -> None:
        rows.append((name, ok, detail))

    row("job publish-github-release", args.github_release == "success", args.github_release)
    row("job publish-nuget", args.nuget == "success", args.nuget)

    wait_minutes = args.wait_minutes if args.nuget == "success" else 0
    missing_ids = wait_for_feed(args.feed_url, args.version, wait_minutes)
    row(f"nuget.org ({len(PACKAGES)} packages)", not missing_ids, ", ".join(missing_ids))

    view = subprocess.run(
        [args.gh, "release", "view", args.tag, "--repo", args.repo, "--json", "assets,body"],
        capture_output=True,
        text=True,
        check=False,
    )
    assets: set[str] = set()
    if view.returncode == 0:
        data = json.loads(view.stdout)
        assets = {a["name"] for a in data.get("assets", [])}
    absent = sorted(set(expected_assets(args.version)) - assets)
    if view.returncode != 0:
        row("GitHub release assets", False, f"cannot read the release: {view.stderr.strip()}")
    else:
        row("GitHub release assets", not absent, ", ".join(absent))

    table = "| Destination | State | Detail |\n| --- | --- | --- |\n" + "".join(
        f"| {name} | {'ok' if ok else 'MISSING'} | {detail} |\n" for name, ok, detail in rows
    )
    print(table)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as handle:
            handle.write(f"## Publish state of {args.tag}\n\n{table}")

    failed = [name for name, ok, _ in rows if not ok]
    if failed:
        print(f"not finalized; re-run the failed jobs after fixing: {', '.join(failed)}", file=sys.stderr)
        return 1

    edit = subprocess.run(
        [args.gh, "release", "edit", args.tag, "--repo", args.repo, "--draft=false"],
        check=False,
    )
    if edit.returncode != 0:
        print("gh release edit --draft=false failed; re-run publish-finalize.", file=sys.stderr)
        return 1
    print(f"{args.tag} is public")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    kind = sub.add_parser("tag-kind", help="print release, prerelease or none for a ref name")
    kind.add_argument("ref_name")

    verify = sub.add_parser("verify", help="check packages and tag before the first push")
    verify.add_argument("--nupkgs", type=Path, required=True)
    verify.add_argument("--tag", help="the tag name, for example v0.1.2")
    verify.add_argument("--nuget-only", action="store_true")

    push = sub.add_parser("nuget-push", help="push Cider packages to nuget.org")
    push.add_argument("--group", choices=("runtime", "sdk", "all"), default="all")
    push.add_argument("--nupkgs", type=Path, required=True)
    push.add_argument("--source", default=NUGET_SOURCE)
    push.add_argument("--api-key-env", default="NUGET_API_KEY")
    push.add_argument("--attempts", type=int, default=3)
    push.add_argument("--pause", type=float, default=30)
    push.add_argument("--dotnet", default="dotnet")

    final = sub.add_parser("finalize", help="check every destination, then un-draft the release")
    final.add_argument("--tag", required=True)
    final.add_argument("--repo", required=True)
    final.add_argument("--version", required=True)
    final.add_argument("--prerelease", choices=("true", "false"), required=True)
    final.add_argument("--github-release", required=True)
    final.add_argument("--nuget", required=True)
    final.add_argument("--wait-minutes", type=float, default=15)
    final.add_argument("--gh", default="gh")
    final.add_argument("--feed-url", default=FLAT_CONTAINER)

    args = parser.parse_args(argv)
    if args.command == "tag-kind":
        print(tag_kind(args.ref_name))
        return 0
    if args.command == "verify":
        return cmd_verify(args)
    if args.command == "nuget-push":
        return cmd_nuget_push(args)
    return cmd_finalize(args)


if __name__ == "__main__":
    raise SystemExit(main())
