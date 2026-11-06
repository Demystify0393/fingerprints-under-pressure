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

# Input
def read_table_hash(version_file_path: Path) -> str:
    """
    Extract the input table's hash from its version file.

    A missing file or a missing hash line causes an error. The split table must record the identity of the
    artifact it was built on.
    """
    if not version_file_path.is_file():
        sys.exit(f"Input table version file not found: {version_file_path}")
    for line in version_file_path.read_text(encoding="utf-8").splitlines():
        if line.startswith(TABLE_HASH_LINE_PREFIX):
            return line.split("=", 1)[1].strip()
    sys.exit(f"No {TABLE_HASH_LINE_PREFIX} line in {version_file_path}")

def load_kept_records(input_table_path: Path) -> tuple[list[dict], str]:
    """
    Read the frozen ledger (read-only) and return (kept records, table hash).

    Kept rows only - excluded images have no role to assign. Fails if
    the table is missing or empty.
    """
    input_table_hash = read_table_hash(INPUT_TABLE_VERSION_PATH)

    with input_table_path.open(encoding="utf-8", newline="") as ledger_file:
        all_records = list(csv.DictReader(ledger_file))
    kept_records = [record for record in all_records if record["kept"] == "1"]
    if not kept_records:
        sys.exit("No kept rows found")
    return kept_records, input_table_hash

# Assignment
def assign_split_roles(kept_records: list[dict]) -> dict:
    """
    Assign split and coverage to every kept record.

    Per (dataset, group, class) cell: path-sort first, then one seeded shuffle per cell -
    the assignment is reproducible on any machine. Cold-start cells get the substrate fractions (no test)
    and scored cells get 70/10/20. Returns per-cell split counts for the report and the integrity checks.
    """
    cells: defaultdict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for record in kept_records:
        cells[(record["dataset"], record["group"], record["class"])].append(record)

    cell_counts: defaultdict[tuple[str, str, str], dict] = defaultdict(
        lambda: {split_name: 0 for split_name in SPLIT_NAMES})
    for cell_key in sorted(cells):
        dataset_name, generator_group, image_class = cell_key
        members = sorted(cells[cell_key], key=lambda record: record["rel_path"])
        cell_rng = random.Random(
            f"{cfg.SPLIT_SEED}:{dataset_name}:{generator_group}:{image_class}")
        cell_rng.shuffle(members)

        if dataset_name == "coldstart":
            num_train, num_cal, num_test = split_counts(
                len(members), cfg.COLDSTART_TRAIN_FRAC, cfg.COLDSTART_CAL_FRAC)
        else:
            num_train, num_cal, num_test = split_counts(
                len(members), cfg.TRAIN_FRAC, cfg.CALIBRATION_FRAC)
        # Cold-start cells have no test and every scored cell needs all three.
        assert num_cal >= 1 and (num_test >= 1 or dataset_name == "coldstart"), \
            f"Empty split in {cell_key}"

        for position, record in enumerate(members):
            record["split"] = ("train" if position < num_train
                               else "cal" if position < num_train + num_cal
                               else "test")
            record["coverage"] = coverage_label(dataset_name, record["split"])
            cell_counts[cell_key][record["split"]] += 1
    return cell_counts


def assert_integrity(kept_records: list[dict], cell_counts: dict) -> None:
    """
    Two checks before anything is written:
        1. Every image received exactly one split row (Nature's global split can never leak an image into two roles)
        2. Assigned roles cover every kept record (no image lost or duplicated)
    """
    times_seen: defaultdict[tuple[str, str], int] = defaultdict(int)
    for record in kept_records:
        times_seen[(record["dataset"], record["rel_path"])] += 1
    assert all(count == 1 for count in times_seen.values()), \
        "An image received two split rows"
    assigned_total = sum(sum(counts.values()) for counts in cell_counts.values())
    assert assigned_total == len(kept_records), "Assignment mismatch"

# Reports
def print_logo_folds(cell_counts: dict) -> list[str]:
    """
    Print (and return) the six LOGO folds: one per scored fake generator.
    Fit = the other five fakes' train anchors + Nature train; score = the
    holdout cell's cal+test. Nature reals score in every fold.
    """
    scored_fake_generators = sorted(
        generator_group
        for (dataset_name, generator_group, image_class) in cell_counts
        if dataset_name == "genimage" and image_class == "fake")
    print("\nLOGO folds (fit = five other fakes' train + Nature train; score = holdout cell):")
    for generator_group in scored_fake_generators:
        print(f" Fold holdout={generator_group}")
    return scored_fake_generators

# Output
def text_for_hashing(input_table_hash: str, fingerprint: str,
                               sorted_records: list[dict]) -> str:
    """
    The split table's identity: provenance lines + every row, tab-joined, in sorted order.
    """
    lines = [
        "# Frozen Split Table",
        f"input_table={INPUT_TABLE_PATH.as_posix()}",
        f"input_table_hash={input_table_hash}",
        f"splits_config_fingerprint={fingerprint}",
        f"seed={cfg.SPLIT_SEED}",
    ] + ["\t".join(record[column] for column in SPLIT_COLUMNS)
         for record in sorted_records]
    return "\n".join(lines) + "\n"


def write_split_manifest(manifest_path: Path, sorted_records: list[dict]) -> None:
    """The frozen split table: one row per kept image with its role."""
    with manifest_path.open("w", newline="", encoding="utf-8") as manifest_file:
        writer = csv.writer(manifest_file, lineterminator="\n")
        writer.writerow(SPLIT_COLUMNS)
        for record in sorted_records:
            writer.writerow([record[column] for column in SPLIT_COLUMNS])


def write_split_version(version_path: Path, input_table_hash: str, fingerprint: str,
                        totals: dict, scored_fake_generators: list[str],
                        split_hash: str) -> None:
    """
    Provenance record. generated_utc is written but display-only:
    the hash excludes it.
    """
    lines = [
        "# Split Table",
        f"generated_utc={datetime.now(UTC).isoformat()}",
        f"input_table={INPUT_TABLE_PATH.as_posix()}",
        f"input_table_hash={input_table_hash}",
        f"splits_config_fingerprint={fingerprint}",
        f"seed={cfg.SPLIT_SEED}",
        f"split_hash=sha256:{split_hash}",
        f"version={split_hash}",
        (f"rows={sum(totals.values())} train={totals['train']} "
        f"cal={totals['cal']} test={totals['test']}"),
        "folds:",
    ]
    lines += [f" - holdout={generator_group}" for generator_group in scored_fake_generators]
    version_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

# Driver
def main() -> None:
    """
    Driver: load frozen table -> assign roles -> verify integrity
    -> report -> freeze under a hash.
    An existing split table won't be overwritten.
    """
    manifest_path = OUTPUT_DIR / "split_manifest.csv"
    version_path = OUTPUT_DIR / "split_version.txt"
    if manifest_path.exists():
        sys.exit("split_manifest.csv exists.\n")
    if not INPUT_TABLE_PATH.is_file():
        sys.exit(f"Input table not found: {INPUT_TABLE_PATH}")

    print("Frozen Split Table")
    print(f"Pins: SPLIT_SEED={cfg.SPLIT_SEED}  "
          f"Scored train/cal/test={cfg.TRAIN_FRAC}/{cfg.CALIBRATION_FRAC}/{cfg.TEST_FRAC}  "
          f"Substrate train/cal={cfg.COLDSTART_TRAIN_FRAC}/{cfg.COLDSTART_CAL_FRAC}")

    kept_records, input_table_hash = load_kept_records(INPUT_TABLE_PATH)
    print(f"Input table: {INPUT_TABLE_PATH} Kept records: {len(kept_records)}")

    cell_counts = assign_split_roles(kept_records)
    assert_integrity(kept_records, cell_counts)

    totals = {split_name: sum(counts[split_name] for counts in cell_counts.values())
              for split_name in SPLIT_NAMES}
    scored_fake_generators = print_logo_folds(cell_counts)
    sorted_records = sorted(kept_records, key=lambda record:
                            (record["dataset"], record["group"],
                             record["class"], record["rel_path"]))
    fingerprint = config_fingerprint()
    canonical_text = text_for_hashing(input_table_hash, fingerprint, sorted_records)
    split_hash = hashlib.sha256(canonical_text.encode("utf-8")).hexdigest()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    write_split_manifest(manifest_path, sorted_records)
    write_split_version(version_path, input_table_hash, fingerprint,
                        totals, scored_fake_generators, split_hash)

    print(f"\nWrote {manifest_path}")
    print(f"Wrote {version_path}")
    print(f"Version: {split_hash}")

if __name__ == "__main__":
    main()
