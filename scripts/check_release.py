"""Verify that the source tree contains no data, weights, or local artifacts."""
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
TEXT_SUFFIXES = {".py", ".md", ".toml", ".txt", ".json", ".cff", ".typed", ".in"}
SPECIAL = {".gitignore", "LICENSE"}
FORBIDDEN_DIRS = {"data", "datasets", "weights", "checkpoints", "external", "outputs", "runs", "wandb", "__pycache__", "build", "dist"}


def main():
    problems, files = [], []
    for path in ROOT.rglob("*"):
        relative = path.relative_to(ROOT)
        if ".git" in relative.parts:
            continue
        if path.is_symlink():
            problems.append(f"symbolic link: {relative}")
            continue
        if path.is_dir():
            if path.name in FORBIDDEN_DIRS or path.name.endswith(".egg-info"):
                problems.append(f"generated/external directory: {relative}")
            continue
        files.append(path)
        if path.name not in SPECIAL and path.suffix not in TEXT_SUFFIXES:
            problems.append(f"unexpected artifact type: {relative}")
            continue
        if path.stat().st_size > 512 * 1024:
            problems.append(f"unexpected large file: {relative}")
            continue
        text = path.read_text(encoding="utf-8")
        # Construct these tokens to keep the scanner itself publishable.
        prefixes = ("/" + "home/", "/" + "data2/", "/" + "workspace/")
        if any(prefix in text for prefix in prefixes):
            problems.append(f"machine-specific absolute path: {relative}")
        if re.search(r"(?:gh[pousr]_)[A-Za-z0-9]{30,}|AKIA[A-Z0-9]{16}", text):
            problems.append(f"credential-like token: {relative}")
    if problems:
        raise SystemExit("Release check failed:\n" + "\n".join(problems))
    print(f"Release check passed: {len(files)} text/source files, {sum(p.stat().st_size for p in files):,} bytes; no external assets or symlinks.")


if __name__ == "__main__":
    main()
