"""File hashing."""

import hashlib
from pathlib import Path

# Bytes read per step: 1 MiB keeps memory flat on multi-GB videos; does not change the hash (session 1 spec).
CHUNK_BYTES = 1 << 20


def sha256_file(path):
    """SHA-256 of a file's bytes, read in 1 MiB chunks; returns the lower-case hex digest."""
    digest = hashlib.sha256()
    with open(Path(path), "rb") as f:
        while chunk := f.read(CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()
