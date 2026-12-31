"""Re-use frozen independent questions for each stage of a recovery study."""
from workshop_lab.evidence.deck import register,collect,sha as file_digest


def sha(p):
    """Record the bytes of the registered input file."""
    return file_digest(p)


__all__=["sha","register","collect"]
