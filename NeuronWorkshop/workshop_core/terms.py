"""Research agreement for Neuron Workshop. Local acknowledgement only."""
import hashlib
import os
from pathlib import Path
import sys
import tempfile

TEXT = """Neuron Workshop is experimental software for working with models and research data. Results can be incorrect. Edits, conversions, training and scripts may damage files, consume resources or cause data loss. Work on copies, keep independent backups and verify a restore before discarding any original.

Use only systems, models, code and data you are authorized to use. Protect personal information and follow applicable law and third-party licenses. Some tools use external programs, downloads, devices or network services. Review a tool and its inputs before running it.

You choose which operations to run. You accept the risks and take responsibility for your use, including any generated code you choose to run. Advanced execution requires a separate acknowledgement and can still have security risks.

To the extent permitted by law, Hohasha provides the software as is, without warranties, and disclaims liability for loss arising from its use. Nothing in these terms limits rights or liabilities that applicable law does not allow the parties to waive.

If you disagree, close the application and do not run the tools. This agreement does not change third-party licenses or grant rights to models or datasets."""
KEY = hashlib.sha256(TEXT.encode()).hexdigest()
def receipt():
    return Path.home() / ".neuron-workshop" / ("agreement-" + KEY + ".txt")

def accepted():
    try:
        f = receipt()
        return f.is_file() and not f.is_symlink() and f.stat().st_size < 100 and f.read_text("ascii").strip() == KEY
    except (OSError, UnicodeError):
        return False

def consent(key):
    if key != KEY:
        raise ValueError("Read the current agreement before accepting.")
    f = receipt()
    if not accepted():
        f.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if f.parent.is_symlink() or getattr(f.parent.lstat(), "st_file_attributes", 0) & 1024:
            raise ValueError("Choose an unlinked user preferences folder.")
        with tempfile.NamedTemporaryFile(dir=f.parent, delete=False) as stream:
            stream.write((KEY + "\n").encode("ascii"))
        try:
            os.replace(stream.name, f)
        finally:
            Path(stream.name).unlink(missing_ok=True)
    return True

def require_agreement():
    if accepted():
        return
    print("Hohasha  /  Neuron Workshop  ·  Application and research agreement\n\n" + TEXT, file=sys.stderr)
    print("\nOnly the agreement version is saved locally. No acceptance data is sent.",file=sys.stderr)
    if not sys.stdin or not sys.stdin.isatty():
        raise SystemExit("Run Workshop interactively once to review the agreement.")
    if input("Type AGREE to continue or press Enter to cancel > ").strip() != "AGREE":
        raise SystemExit("Cancelled. No operation started.")
    consent(KEY)

