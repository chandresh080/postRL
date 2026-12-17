"""Package the training and evaluation source tree for upload as a Kaggle dataset.

The archive is deterministic (sorted entries, fixed timestamps, fixed permissions)
and excludes generated datasets, results, credentials, model weights and caches.

Example::

    python scripts/gridrl/package_source.py \
        --output dist/postrl_source_v3.zip
"""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

INCLUDE_PATTERNS: tuple[str, ...] = (
    "src/gridrl/**/*.py",
    "configs/gridrl/*.yaml",
    "scripts/gridrl/*.py",
    "docs/gridrl/*.md",
    "tests/gridrl/*.py",
    "notebooks/kaggle/postrl-v3.ipynb",
)
INCLUDE_FILES: tuple[str, ...] = (
    "pyproject.toml",
    "README.md",
    "LICENSE",
    "requirements-gridrl-sft.txt",
)
EXCLUDE_PARTS = frozenset(
    {"__pycache__", ".ipynb_checkpoints", ".pytest_cache", ".ruff_cache"}
)
FIXED_DATE = (1980, 1, 1, 0, 0, 0)


def _is_excluded(path: Path) -> bool:
    if any(part in EXCLUDE_PARTS for part in path.parts):
        return True
    return path.suffix in {".pyc", ".pyo"}


def collect_files(root: str | Path) -> list[Path]:
    root = Path(root)
    files: set[Path] = set()
    for pattern in INCLUDE_PATTERNS:
        for path in root.glob(pattern):
            if path.is_file() and not _is_excluded(path):
                files.add(path)
    for name in INCLUDE_FILES:
        path = root / name
        if path.is_file() and not _is_excluded(path):
            files.add(path)
    return sorted(files, key=lambda item: item.relative_to(root).as_posix())


def _zip_info(name: str) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(name, date_time=FIXED_DATE)
    info.compress_type = zipfile.ZIP_DEFLATED
    info.create_system = 3
    info.external_attr = 0o100644 << 16
    return info


def build_archive(
    root: str | Path = REPO_ROOT,
    output: str | Path = "dist/postrl_source_v3.zip",
) -> dict[str, object]:
    root = Path(root)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    files = collect_files(root)
    if not files:
        raise FileNotFoundError(f"no source files found under {root}")

    entries: list[dict[str, object]] = []
    payloads: dict[str, bytes] = {}
    for path in files:
        relative = path.relative_to(root).as_posix()
        data = path.read_bytes()
        payloads[relative] = data
        entries.append(
            {
                "path": relative,
                "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        )

    manifest = {
        "schema": "voltrl-phase3-source-manifest-v1",
        "file_count": len(entries),
        "total_bytes": sum(int(entry["bytes"]) for entry in entries),
        "files": entries,
    }
    manifest_bytes = (
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")

    temporary = output.with_suffix(output.suffix + ".tmp")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        archive.writestr(_zip_info("SOURCE_MANIFEST.json"), manifest_bytes)
        for relative in sorted(payloads):
            archive.writestr(_zip_info(relative), payloads[relative])
    temporary.replace(output)

    result = dict(manifest)
    result["archive"] = str(output)
    result["archive_bytes"] = output.stat().st_size
    result["archive_sha256"] = hashlib.sha256(output.read_bytes()).hexdigest()
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(REPO_ROOT))
    parser.add_argument(
        "--output", default=str(REPO_ROOT / "dist" / "postrl_source_v3.zip")
    )
    args = parser.parse_args(argv)
    result = build_archive(args.root, args.output)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
