#!/usr/bin/env python3
"""Restore losslessly deduplicated outputs; runnable from any working directory."""

import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
CONFIGS = (
    "cores20_base128",  # This output is retained in the submission ZIP.
    "cores5_base128",
    "cores20_base64",
    "cores20_base128x256",
)
CHUNK_SIZE = 1024 * 1024


def expected_output(config):
    record = ROOT / "results" / config / "verification.json"
    data = json.loads(record.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid verification record: {record}")
    size, digest = data.get("bytes_per_tensor"), data.get("output_sha256")
    if (type(size) is not int or size <= 0 or not isinstance(digest, str)
            or re.fullmatch(r"[0-9a-fA-F]{64}", digest) is None):
        raise ValueError(f"Invalid expected size or SHA-256: {record}")
    return size, digest.lower()


def verify(path, expected):
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK_SIZE), b""):
            size += len(chunk)
            digest.update(chunk)
    if (size, digest.hexdigest()) != expected:
        raise ValueError(f"Size or SHA-256 mismatch; file left untouched: {path}")


def restore(source, target, expected):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
                mode="wb", dir=target.parent, prefix=".restore-output-",
                delete=False) as destination:
            temporary = Path(destination.name)
            with source.open("rb") as stream:
                for chunk in iter(lambda: stream.read(CHUNK_SIZE), b""):
                    destination.write(chunk)
            destination.flush()
            os.fsync(destination.fileno())
        verify(temporary, expected)
        try:
            # Atomic publication without replacing a concurrently created file.
            os.link(temporary, target)
        except FileExistsError:
            verify(target, expected)
            print(f"KEEP     {target.relative_to(ROOT)} (already valid)")
        else:
            print(f"RESTORED {target.relative_to(ROOT)}")
    finally:
        if temporary is not None:
            temporary.unlink()


def main():
    records = {config: expected_output(config) for config in CONFIGS}
    expected = records[CONFIGS[0]]
    if any(record != expected for record in records.values()):
        raise ValueError("Verification records disagree; outputs are not identical.")
    paths = [ROOT / "results" / config / "output.bin" for config in CONFIGS]
    source = paths[0]
    verify(source, expected)
    # Preflight every existing output before creating any missing output.
    missing = []
    for path in paths[1:]:
        if os.path.lexists(path):
            verify(path, expected)
        else:
            missing.append(path)
    print(f"SOURCE   {source.relative_to(ROOT)} ({expected[0]} bytes; SHA-256 OK)")
    for path in paths[1:]:
        if path in missing:
            restore(source, path, expected)
        else:
            print(f"KEEP     {path.relative_to(ROOT)} (already valid)")
    print(f"OK: all {len(paths)} outputs match their verification records.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)
