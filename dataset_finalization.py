"""
dataset_finalization.py - Finalization of the dataset population.

The dataset will include only GenImage directories that will be scored and pinned cold-start categories as noted.
There will be a set cold-start row cap set by the constant COLDSTART_CELL_CAP.
A candidate image survives only if it is fully decodable, has a minimum of specified specs (min dimensions, etc.).
A candidate image must also survive the deduplication process - phash-64 bit, near-duplicate Hamming distance <=
DEDUPE_HAMMING_MAX.

Outputs: data_manifest.csv (one row per unique image with every image exclusion noted) and
dataset_version.txt (counts, pins, environment, notes)
"""

import sys
from pathlib import Path
from typing import TypedDict

import numpy as np

import config as cfg

# Constants
GENIMAGE_ROOT = Path(cfg.GENIMAGE_ROOT)
COLDSTART_ROOT = Path(cfg.COLDSTART_ROOT)
# Take output path arg or use default
OUTPUT_DIR = Path(sys.argv[1] if len(sys.argv) > 1 else Path("outputs/finalized_data"))
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
LEDGER_COLUMNS = ["dataset", "group", "class", "rel_path", "width", "height",
                  "format", "mode", "has_exif", "phash", "kept",
                  "excluded_reason", "dup_of", "dup_dist"]

# Lookup table with 256 entries - population count used for Hamming distance calc
_POPCOUNT_TABLE = np.array([value.bit_count() for value in range(256)], dtype=np.uint8)

# Record for each image (a ledger for the image)
ImageRecord = TypedDict("ImageRecord", {
    "dataset": str,          # "genimage" | "coldstart"
    "group": str,            # generator (genimage) or category (coldstart)
    "class": str,            # "real" | "fake"
    "rel_path": str,         # Path relative to the dataset root
    "abs_path": str,         # Absolute path (decode input - internal only)
    "kept": int,             # 1 = in the population, 0 = excluded by a rule
    "excluded_reason": str,  # rule name and detail; "" while kept
    "dup_of": str,           # rel_path of the kept image it collided with
    "dup_dist": int,         # Hamming distance of that collision
    "decoded_ok": bool,      # Decode result (internal)
    "format": str,           # PIL-reported format, ex. "JPEG"
    "mode": str,             # PIL pixel mode, ex. "RGB"
    "has_exif": int,         # 1 if the file carries EXIF metadata
    "width": int,            # Native pixel width
    "height": int,           # Native pixel height
    "phash": int,            # 64-bit perceptual hash, big-endian integer
    "error": str,            # Decode-failure detail (internal)
})

# Hashing
