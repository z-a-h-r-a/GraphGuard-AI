"""Reproducible data acquisition for the Elliptic Bitcoin Transaction Dataset.

Supported acquisition strategies (tried in order):

1. **Kaggle API** - official source (https://www.kaggle.com/datasets/ellipticco/elliptic-data-set).
   Requires the ``kaggle`` package and ``~/.kaggle/kaggle.json`` credentials.
2. **Hugging Face mirror** - community mirror ``yhoma/elliptic-bitcoin-dataset``
   served over HTTPS, no credentials required.
3. **Manual download** - printed instructions for placing the three CSV files
   into ``data/raw/`` by hand.

The raw dataset is never committed to git (see ``.gitignore``).
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
import urllib.request
from pathlib import Path

from src.config import CLASSES_FILE, EDGES_FILE, FEATURES_FILE, RAW_DIR

# Expected raw file sizes (bytes) - used as a cheap integrity check.
EXPECTED_SIZES = {
    FEATURES_FILE: 690_000_000,  # ~690 MB (HF mirror); Kaggle copy may differ slightly
    CLASSES_FILE: 3_305_144,
    EDGES_FILE: 4_470_584,
}

HF_BASE = "https://huggingface.co/datasets/yhoma/elliptic-bitcoin-dataset/resolve/main"
HF_SOURCES = {
    FEATURES_FILE: f"{HF_BASE}/{FEATURES_FILE}",
    CLASSES_FILE: f"{HF_BASE}/{CLASSES_FILE}",
    EDGES_FILE: f"{HF_BASE}/{EDGES_FILE}",
}

KAGGLE_DATASET = "ellipticco/elliptic-data-set"


def _human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if abs(n) < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def file_looks_valid(path: Path, name: str) -> bool:
    """Cheap sanity check: file exists and is not drastically smaller than expected."""
    if not path.exists():
        return False
    size = path.stat().st_size
    expected = EXPECTED_SIZES.get(name)
    if expected is None:
        return size > 0
    # allow 5% deviation (mirrors may differ in line endings / compression)
    return size >= expected * 0.95


def download_with_progress(url: str, dest: Path, timeout: int = 60) -> None:
    """Stream ``url`` to ``dest`` with a simple progress report."""
    tmp = dest.with_suffix(dest.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "GraphGuardAI/0.1"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        total = int(response.headers.get("Content-Length") or 0)
        start = time.time()
        downloaded = 0
        with open(tmp, "wb") as handle:
            while True:
                chunk = response.read(1 << 20)
                if not chunk:
                    break
                handle.write(chunk)
                downloaded += len(chunk)
                if total:
                    pct = 100 * downloaded / total
                    speed = downloaded / max(time.time() - start, 1e-6)
                    print(
                        f"  {dest.name}: {pct:5.1f}% "
                        f"({_human(downloaded)}/{_human(total)}) "
                        f"({_human(speed)}/s)",
                        end="\r",
                        flush=True,
                    )
        print()
    tmp.replace(dest)


def try_kaggle(dest_dir: Path) -> bool:
    """Attempt an official Kaggle download. Returns True on success."""
    try:
        import kaggle  # type: ignore
    except Exception:
        print("[download] Kaggle API package/credentials not available.")
        return False
    try:
        print(f"[download] Fetching {KAGGLE_DATASET} via Kaggle API ...")
        kaggle.api.dataset_download_files(
            KAGGLE_DATASET, path=str(dest_dir), unzip=True, force=False
        )
        return all(
            file_looks_valid(dest_dir / name, name)
            for name in (FEATURES_FILE, CLASSES_FILE, EDGES_FILE)
        )
    except Exception as exc:  # pragma: no cover - depends on credentials
        print(f"[download] Kaggle download failed: {exc}")
        return False


def try_huggingface(dest_dir: Path) -> bool:
    """Download the three CSVs from the public Hugging Face mirror."""
    print("[download] Fetching files from Hugging Face mirror ...")
    ok = True
    for name, url in HF_SOURCES.items():
        dest = dest_dir / name
        if file_looks_valid(dest, name):
            print(f"[download] {name} already present, skipping.")
            continue
        try:
            download_with_progress(url, dest)
        except Exception as exc:
            print(f"[download] Failed to download {name}: {exc}")
            ok = False
            continue
        if not file_looks_valid(dest, name):
            print(
                f"[download] {name} failed size check "
                f"({dest.stat().st_size if dest.exists() else 0} bytes)."
            )
            ok = False
    return ok


def print_manual_instructions() -> None:
    print(
        """
[download] Automatic download unavailable. Manual steps:

  1. Open https://www.kaggle.com/datasets/ellipticco/elliptic-data-set
  2. Download the dataset zip and extract it.
  3. Copy these three files into data/raw/ :
       elliptic_txs_features.csv   (~690 MB)
       elliptic_txs_classes.csv    (~3.2 MB)
       elliptic_txs_edgelist.csv   (~4.3 MB)

  Alternative (no Kaggle account): the Hugging Face mirror
       https://huggingface.co/datasets/yhoma/elliptic-bitcoin-dataset
    provides the same three files for direct HTTPS download.

  Or re-run:  python -m src.data.download --source huggingface
"""
    )


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def write_manifest(dest_dir: Path) -> None:
    """Record file sizes + checksums for provenance (manifest is committed, data is not)."""
    lines = ["# Elliptic raw data manifest (files themselves are gitignored)", ""]
    for name in (FEATURES_FILE, CLASSES_FILE, EDGES_FILE):
        path = dest_dir / name
        if path.exists():
            lines.append(f"{name}: size={path.stat().st_size} sha256={sha256_of(path)}")
        else:
            lines.append(f"{name}: MISSING")
    (dest_dir / "MANIFEST.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download the Elliptic dataset.")
    parser.add_argument(
        "--source",
        choices=["auto", "kaggle", "huggingface", "none"],
        default="auto",
        help="Acquisition strategy (default: auto).",
    )
    parser.add_argument("--dest", type=Path, default=RAW_DIR)
    args = parser.parse_args(argv)

    args.dest.mkdir(parents=True, exist_ok=True)

    if args.source == "none":
        print_manual_instructions()
        return 1

    complete = all(
        file_looks_valid(args.dest / name, name)
        for name in (FEATURES_FILE, CLASSES_FILE, EDGES_FILE)
    )
    if complete:
        print("[download] All raw files already present in", args.dest)
        write_manifest(args.dest)
        return 0

    success = False
    if args.source in ("auto", "kaggle"):
        success = try_kaggle(args.dest)
    if not success and args.source in ("auto", "huggingface"):
        success = try_huggingface(args.dest)

    if not success:
        print_manual_instructions()
        return 1

    write_manifest(args.dest)
    print("[download] Dataset ready in", args.dest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
