"""What each result was made from: code version, data fingerprints, seed and settings."""
import hashlib
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPLIT_FILES = ("classes.csv", "prompt.txt", "train.csv", "val.csv", "test.csv")


def _git(*args, cwd=ROOT):
    out = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
    return out.stdout.strip() if out.returncode == 0 else None


def _md5(chunks):
    digest = hashlib.md5()
    for chunk in chunks:
        digest.update(chunk)
    return digest.hexdigest()


def splits_md5(split_dir):
    """One fingerprint for all the split files: changes if any real image, label or the prompt changes."""
    return _md5(Path(split_dir, name).read_bytes() for name in SPLIT_FILES if Path(split_dir, name).exists())


def synthetic_md5(synthetic_dir):
    """Fingerprint of the synthetic set: its manifest.csv if present, otherwise every file's path and size."""
    synthetic_dir = Path(synthetic_dir)
    manifest = synthetic_dir / "manifest.csv"
    if manifest.exists():
        return _md5([manifest.read_bytes()])
    files = sorted(p for p in synthetic_dir.rglob("*") if p.is_file())
    return _md5(f"{p.relative_to(synthetic_dir)}:{p.stat().st_size}\n".encode() for p in files)


def provenance(args, synthetic_dir=None, extended_splits=None):
    return {
        "seed": args.seed,
        "git_commit": _git("rev-parse", "HEAD"),
        # Changes inside the DataDream submodule are datadream_setup.py's generated edits, never
        # committed, so they are recorded on their own and don't count as uncommitted code.
        "git_uncommitted_changes": bool(_git("status", "--porcelain", "--untracked-files=no",
                                             "--ignore-submodules=dirty")),
        "datadream_modified": bool(_git("status", "--porcelain", "--untracked-files=no", cwd=ROOT / "DataDream")),
        "datadream_commit": _git("rev-parse", "HEAD", cwd=ROOT / "DataDream"),
        "splits_md5": splits_md5(args.splits),
        "extended_splits_md5": splits_md5(extended_splits) if extended_splits else None,
        "synthetic_dir": str(synthetic_dir) if synthetic_dir else None,
        "synthetic_md5": synthetic_md5(synthetic_dir) if synthetic_dir else None,
        "settings": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
    }
