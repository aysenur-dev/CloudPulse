"""CloudPulse source integrity checks."""

import hashlib

from pathlib import Path

from .settings import load_sources, source_path


def sha256_file(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for chunk in iter(
            lambda: f.read(4 * 1024 * 1024),
            b""
        ):

            h.update(chunk)

    return h.hexdigest()


def verify_source(source_key):

    record = load_sources()[source_key]
    path = source_path(source_key)

    actual = sha256_file(path)

    if actual != record["sha256"]:

        raise ValueError(
            f"SHA256 mismatch: {source_key}"
        )

    if path.stat().st_size != record["size_bytes"]:

        raise ValueError(
            f"File size mismatch: {source_key}"
        )

    return path


def verify_all_sources():

    sources = load_sources()

    results = []

    for key in sources:

        path = verify_source(key)

        results.append({
            "source": key,
            "path": str(path),
            "verified": True
        })

    return results
