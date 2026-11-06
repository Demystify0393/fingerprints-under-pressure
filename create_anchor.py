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
from datetime import datetime, timezone, UTC
import hashlib
import io
import json
import sys
from pathlib import Path
from PIL import Image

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

# Input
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

# Paths
def get_source_path(split_record: dict) -> Path:
    """
    Gets the filesystem path of the original image: dataset root + ledger rel_path.
    """
    dataset_name = split_record["dataset"]
    if dataset_name not in DATASET_ROOTS:
        sys.exit(f"No root pinned for dataset '{dataset_name}'")
    return DATASET_ROOTS[dataset_name] / split_record["rel_path"]

def probe_source_paths(split_records: list[dict]) -> None:
    """
    Probe one source path per dataset (first record) before actual run is initiated - save time if there's an error.
    """
    probed_datasets: set[str] = set()
    for split_record in split_records:
        dataset_name = split_record["dataset"]
        if dataset_name in probed_datasets:
            continue
        probed_datasets.add(dataset_name)
        source = get_source_path(split_record)
        if not source.is_file():
            sys.exit(f"Source not found for {dataset_name}: {source} - fix get_source_path()")

def set_anchor_path(split_record: dict) -> Path:
    """
    Sets where the anchor bytes live: <run>/<dataset>/<group>/<class>/<name>.jpg.

    Group and class are mirrored, so anchors should stay collision-free.
    """
    anchor_name = Path(split_record["rel_path"]).with_suffix(".jpg").name
    return (OUTPUT_DIR / split_record["dataset"] / split_record["group"] / split_record["class"] / anchor_name)

def make_anchor_bytes(split_record: dict) -> tuple[bytes, int, int]:
    """
    Transforms an image record (ledger row) into the physical anchor.

    Returns (anchor_bytes, crop_left, crop_top).
    """
    with Image.open(get_source_path(split_record)) as img:
        img.load()
        if img.mode != "RGB":
            img = img.convert("RGB")
        native_width, native_height = img.size
        assert min(native_width, native_height) >= cfg.GEOMETRY_SIZE, f"Source smaller than crop {get_source_path(split_record)}"

        crop_left = (native_width - cfg.GEOMETRY_SIZE) // 2
        crop_top = (native_height - cfg.GEOMETRY_SIZE) // 2
        crop = img.crop((crop_left, crop_top, crop_left + cfg.GEOMETRY_SIZE, crop_top + cfg.GEOMETRY_SIZE))

        anchor_buffer = io.BytesIO()
        crop.save(anchor_buffer, format="JPEG", quality=cfg.ANCHOR_QUALITY, subsampling=cfg.ANCHOR_SUBSAMPLING)
    return anchor_buffer.getvalue(), crop_left, crop_top

# Identity and hashing
def config_fingerprint() -> str:
    """
    SHA-256 hash over every pin in config.py (same as dataset_splits.py).
    """
    pins = {name: value for name, value in vars(cfg).items() if name.isupper() and not name.startswith("_")}
    ground_truth_json = json.dumps(pins, sort_keys=True, default=str)
    return f"sha256: {hashlib.sha256(ground_truth_json.encode("utf-8")).hexdigest()}"

def environment_line() -> str:
    """
    Grabs the PIL encoder environment version to make sure the anchor's identity includes it
    """
    import PIL
    return f"python {sys.version.split()[0]} pillow {PIL.__version__}"

def text_for_hashing(input_split_path: Path, split_hash: str, fingerprint: str,
    environment: str, sorted_anchor_rows: list[dict]) -> str:
        """
        Create anchor's manifest identity: provenance lines, every row (tab-joined and sorted).

        Same split table, config, and environment should give same anchor_hash value.
        """
        lines = [
            "# Frozen Anchor Manifest",
            f"input_split={input_split_path.as_posix()}",
            f"input_split_hash={split_hash}",
            f"anchors_config_fingerprint={fingerprint}",
            f"env={environment}",
        ] + ["\t".join(str(row[column]) for column in MANIFEST_COLUMNS)
             for row in sorted_anchor_rows]
        return "\n".join(lines) + "\n"

def assert_integrity(split_records: list[dict], anchor_rows: list[dict]) -> None:
    """
    Two checks before anything is hashed:
        1. One anchor row per split row.
        2. Every anchor path is unique.
    """
    assert len(anchor_rows) == len(split_records), "Anchor count != split count"
    anchor_paths = [row["anchor_path"] for row in anchor_rows]
    assert len(set(anchor_paths)) == len(anchor_paths), "Anchor path collision"

# Output
def write_anchor_manifest(manifest_path: Path, sorted_anchor_rows: list[dict]) -> None:
    """
    Writes the frozen anchor manifest - one row per kept image.

    Anchor identity: (path, size, sha256, crop offsets).
    """
    with manifest_path.open("w", newline="", encoding="utf-8") as manifest_file:
        writer = csv.writer(manifest_file, lineterminator="\n")
        writer.writerow(MANIFEST_COLUMNS)
        for row in sorted_anchor_rows:
            writer.writerow([row[column] for column in MANIFEST_COLUMNS])

def write_anchor_version(version_path: Path, input_split_path: Path, split_hash: str, fingerprint: str,
    environment: str, num_anchors: int, total_anchor_bytes: int, anchor_hash: str) -> None:
        """
        Provenance record.

        Note that generated_utc is only for display.
        """
        lines = [
            "# Frozen Anchor Manifest",
            f"generated_utc={datetime.now(UTC).isoformat()}",
            f"input_split={input_split_path.as_posix()}",
            f"input_split_hash={split_hash}",
            f"anchors_config_fingerprint={fingerprint}",
            f"env={environment}",
            f"anchor_hash=sha256:{anchor_hash}",
            f"version={anchor_hash}",
            f"rows={num_anchors} bytes={total_anchor_bytes}",
        ]
        version_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

if __name__ == "__main__":
    pass
