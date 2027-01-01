"""Streaming SHA-256 for a caller-provided checkpoint."""
import hashlib

def sha(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()
