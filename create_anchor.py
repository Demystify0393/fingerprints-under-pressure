"""
create_anchor.py - Create the anchor images which will be used for every sequential stage going forward.

Reads the frozen split table and sends each kept image through a pipeline:
    Source file -> full decode -> RGB if required -> center crop 256x256 -> JPEG QF 95, 4:4:4 encode -> stored bytes

The anchor JPEGs will be used for all operations going forward: features, degradation ladders, etc.
The original images will not be used anymore.

Output (defaults to outputs/anchor_images/):
    <dataset>/<group>/<class>/<name>.jpg - One anchor per kept image
    anchor_manifest.csv                  - One row per anchor, joined to its split role
    anchor_version.txt                   - Provenance, anchor_hash, and environment

Usage:
    python create_anchor.py
    python anchor.py outputs/<custom_path>
"""

import csv
import sys
from pathlib import Path

import config as cfg

INPUT_SPLIT_PATH         = Path("outputs/splits/split_manifest.csv")
INPUT_SPLIT_VERSION_PATH = Path("outputs/splits/split_version.txt")
SPLIT_HASH_LINE_PREFIX   = "split_hash="
OUTPUT_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("outputs/anchor_images")

DATASET_ROOTS = {"genimage": Path(cfg.GENIMAGE_ROOT),
                 "coldstart": Path(cfg.COLDSTART_ROOT)}

MANIFEST_COLUMNS = ["dataset", "group", "class", "rel_path", "split", "coverage",
                    "anchor_path", "anchor_bytes", "anchor_sha256",
                    "crop_left", "crop_top"]

def read_split_hash(version_file_path: Path) -> str:
    """
    Extract the frozen split's table hash from split_version.txt.

    Force program exit if file isn't there.
    """
    if not version_file_path.is_file():
        sys.exit(f"Split version not found: {version_file_path}")
    for line in version_file_path.read_text(encoding="utf-8").splitlines():
        if line.startswith(SPLIT_HASH_LINE_PREFIX):
            return line.split("=", 1)[1].strip()
    sys.exit(f"No '{SPLIT_HASH_LINE_PREFIX}' line in {version_file_path}")

def load_split_records(split_manifest_path: Path) -> list[dict]:
    """
    Read the frozen split table.
    """
    if not split_manifest_path.is_file():
        sys.exit(f"Split table not found at: {split_manifest_path}")
    with split_manifest_path.open(encoding="utf-8", newline="") as split_file:
        split_records = list(csv.DictReader(split_file))
    if not split_records:
        sys.exit("Split table is empty")
    return split_records



if __name__ == "__main__":
    pass
