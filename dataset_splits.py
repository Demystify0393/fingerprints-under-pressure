"""
data_splits.py - split table into train/calibration/test sets.

Reads the read-only input table.
Assigns every kept image one role:

  GenImage: train 70% anchor-only | cal 10% full-bank | test 20%
  one global real split shared by all six scored folds (no image in two splits).

  Cold-start substrate: train 90% + cal 10%, both anchor-only. No test. Doesn't touch GenImage.

Method: per (dataset, group, class) cell.
Outputs (default outputs/splits/):
  split_manifest.csv - dataset, group, class, rel_path, split, coverage
  split_version.txt - provenance + split_hash + counts + LOGO fold table
"""
import csv
import hashlib
import json
import random
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import config as cfg

# Constants
INPUT_TABLE_PATH = Path("outputs/finalized_data/data_manifest.csv")
INPUT_TABLE_VERSION_PATH = Path("outputs/finalized_data/dataset_version.txt")
TABLE_HASH_LINE_PREFIX = "csv_sha256="

OUTPUT_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("outputs/splits")
SPLIT_COLUMNS = ["dataset", "group", "class", "rel_path", "split", "coverage"]
SPLIT_NAMES = ("train", "cal", "test")

# Helper functions
def split_counts(cell_size: int, train_fraction: float,
                               calibration_fraction: float) -> tuple[int, int, int]:
    """
    Per-cell counts from the pinned fractions.

    Rounded number of values placed in train and cal. The remainder (whatever the rounding
    left) goes to test, so counts always sum to cell_size.
    """
    num_train = round(train_fraction * cell_size)
    num_cal = round(calibration_fraction * cell_size)
    return num_train, num_cal, cell_size - num_train - num_cal


def coverage_label(dataset_name: str, split_name: str) -> str:
    """
    Feature coverage for one image.

    The substrate: anchor features only, never banked. Scored train images are also anchor-only
    """
    if dataset_name == "coldstart":
        return cfg.COLDSTART_COVERAGE
    return "anchor_only" if split_name == "train" else "full_bank"


def config_fingerprint() -> str:
    """
    SHA-256 over every entry (pin) in config.py (JSON, sorted keys).

    Recorded in split_version.txt so any later entry change is detectable from
    the artifact alone.
    """
    pins = {name: value for name, value in vars(cfg).items()
            if name.isupper() and not name.startswith("_")}
    canonical_json = json.dumps(pins, sort_keys=True, default=str)
    return f"sha256:{hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()}"
