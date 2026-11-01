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

import csv
import hashlib
import random
import sys
from collections import defaultdict
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import TypedDict

import imagehash
import numpy as np
import PIL
from PIL import Image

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
def count_set_bits(xor_of_hash_pairs: np.ndarray) -> np.ndarray:
    """
    Hamming distance is the set bit count of the XOR.

    distance(hash_a, hash_b) == count_set_bits(hash_a ^ hash_b).
    View each unint64 as 8 bytes, one _POPCOUNT_TABLE lookup per byte, then sum the 8 lookups.
    """
    byte_view = xor_of_hash_pairs.view(np.uint8).reshape(*xor_of_hash_pairs.shape, 8)
    return _POPCOUNT_TABLE[byte_view].sum(-1)

def perceptual_hash_64bit(rgb_pixels: Image.Image) -> int:
    """
    64-bit perceptual hash of an RGB image, packed into one big-endian int.

    Visually similar images differ in a few bits, so dedupe rules compare these integers by Hamming distance.
    """
    hash_bits = np.asarray(imagehash.phash(rgb_pixels, hash_size=8).hash, dtype=np.uint8)
    packed_bytes = np.packbits(hash_bits.reshape(-1)).tobytes()
    return int.from_bytes(packed_bytes, "big")

# Decode
def measure_image_file(file_path: str) -> dict:
    """
    Decode test and every fact the later rules need.

    Open the file (decode test) and return EXIF data if any.
    """
    try:
        with Image.open(file_path) as image:
            image_format = image.format or "UNKNOWN"
            pixel_mode = image.mode

            try:
                has_exif = 1 if len(image.getexif()) else 0
            except Exception:
                has_exif = 0
            rgb_pixels = image.convert("RGB")
            width, height = rgb_pixels.size
            return {"decoded_ok": True, "format": image_format, "mode": pixel_mode,
                    "has_exif": has_exif, "width": width, "height": height,
                    "phash": perceptual_hash_64bit(rgb_pixels), "error": ""}
    except Exception as decode_failure:
        return {"decoded_ok": False, "format": "", "mode": "", "has_exif": 0,
                "width": 0, "height": 0, "phash": 0,
                "error": f"{type(decode_failure).__name__}: {decode_failure}"[:200]}

def near_duplicate_pairs(hashes_left: np.ndarray, hashes_right: np.ndarray,
    max_hamming_distance: int, chunk_size: int = 256) -> Iterator[tuple[int, int, int]]:
        """
        Exact pairwise Hamming search between two hash arrays.

        Brute force over all pairs, chunked along the left axis.
        Yields every (index_left, index_right, distance) with distance <= max_hamming_distance.
        """
        for chunk_start in range(0, len(hashes_left), chunk_size):
            distance_block = count_set_bits(
                hashes_left[chunk_start:chunk_start + chunk_size, None] ^ hashes_right[None, :])
            left_indices, right_indices = np.nonzero(distance_block <= max_hamming_distance)
            for row, col in zip(left_indices, right_indices):
                yield chunk_start + int(row), int(col), int(distance_block[row, col])

# Record Handling
def new_candidate_record(dataset_name: str, generator_group: str, image_class: str,
    relative_path: str, absolute_path: str) -> ImageRecord:
        """
        Create one record row. Images are kept by default until a rule excludes it.
        """
        return {"dataset": dataset_name, "group": generator_group, "class": image_class,
                "rel_path": relative_path, "abs_path": absolute_path,
                "kept": 1, "excluded_reason": "", "dup_of": "", "dup_dist": 0,
                "decoded_ok": False, "format": "", "mode": "", "has_exif": 0,
                "width": 0, "height": 0, "phash": 0, "error": ""}

def exclude_record(image_record: ImageRecord, collided_with_path: str,
    hamming_distance: int, exclusion_reason: str) -> None:
        """
        Take one record out of the population with a reason.
        """
        image_record.update(kept=0, excluded_reason=exclusion_reason,
            dup_of=collided_with_path, dup_dist=hamming_distance)

# Scans
def list_image_files(directory: Path) -> list[Path]:
    """
    File discovery. Sorted recursive walk over images.
    """
    return [path for path in sorted(directory.rglob("*"))
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        and not path.name.startswith(".")]

def scan_genimage_candidates(genimage_root: Path) -> tuple[list[ImageRecord], list[str]]:
    """
    Determine roster for GenImage.

    REAL_FOLDER = real class; SCORED_FAKE_FOLDERS = fake class
    """
    candidate_records: list[ImageRecord] = []
    roster_notes: list[str] = []
    for folder in sorted(path for path in genimage_root.iterdir() if path.is_dir()):
        if folder.name == cfg.REAL_FOLDER:
            image_class = "real"
        elif folder.name in cfg.SCORED_FAKE_FOLDERS:
            image_class = "fake"
        else:
            roster_notes.append(
                f"Roster skip: {folder.name} (not in scored roster)")
            continue
        candidate_records += [
            new_candidate_record("genimage", folder.name, image_class,
                                 path.relative_to(genimage_root).as_posix(), str(path))
            for path in list_image_files(folder)]
    return candidate_records, roster_notes

def scan_coldstart_candidates(coldstart_root: Path) -> tuple[list[ImageRecord], list[str]]:
    """
    Determine roster for cold-start substrate.

    Each category folder holds a real subfolder and a fake subfolder.
    """
    real_subfolder_name = cfg.COLDSTART_CLASSES[0]
    fake_subfolder_name = cfg.COLDSTART_CLASSES[1]
    candidate_records: list[ImageRecord] = []
    roster_notes: list[str] = []
    for category_folder in sorted(path for path in coldstart_root.iterdir()
                                  if path.is_dir()):
        if category_folder.name not in cfg.COLDSTART_CATEGORIES:
            roster_notes.append(
                f"Roster skip: {category_folder.name} (not in COLDSTART_CATEGORIES)")
            continue
        for subfolder_name, image_class in ((real_subfolder_name, "real"),
                                            (fake_subfolder_name, "fake")):
            candidate_records += [
                new_candidate_record("coldstart", category_folder.name, image_class,
                                     path.relative_to(coldstart_root).as_posix(), str(path))
                for path in list_image_files(category_folder / subfolder_name)]
    return candidate_records, roster_notes

# Rules
def apply_substrate_cap(coldstart_candidates: list[ImageRecord]) -> tuple[list[ImageRecord], int]:
    """
    Roster cap. Capped rows are never decoded.

    Only a set number of images will be used for the coldstart substrate. A seeded shuffle selects images to be used
    and the others are recorded as substrate_cap.
    """
    cell_members: defaultdict[tuple[str, str], list[ImageRecord]] = defaultdict(list)
    for record in coldstart_candidates:
        cell_members[(record["group"], record["class"])].append(record)

    capped_records: list[ImageRecord] = []
    num_capped = 0
    for category, image_class in sorted(cell_members):
        members = cell_members[(category, image_class)]
        if len(members) <= cfg.COLDSTART_CELL_CAP:
            continue
        random.Random(f"{cfg.SPLIT_SEED}:{category}:{image_class}").shuffle(members)
        for record in members[cfg.COLDSTART_CELL_CAP:]:
            exclude_record(record, "", 0, "substrate_cap")
            capped_records.append(record)
        num_capped += len(members) - cfg.COLDSTART_CELL_CAP
    return capped_records, num_capped

def measure_all_candidates(candidate_records: list[ImageRecord], worker_threads: int = 8) -> None:
    """
    Decode and measure every non-capped candidate in place.

    executor.map preserves input order, so each record zips with its own measurement.
    A decode failure is logged with a reason and excluded
    """
    with ThreadPoolExecutor(max_workers=worker_threads) as pool:
        measurements = pool.map(measure_image_file,
                                [record["abs_path"] for record in candidate_records])
        for record, measurement in zip(candidate_records, measurements):
            record.update(measurement)
            if not record["decoded_ok"]:
                exclude_record(record, "", 0, f"Decode_error ({record['error']})")

def apply_minimum_size_rule(candidate_records: list[ImageRecord]) -> None:
    """
    Make sure native min(width, height) >= MIN_NATIVE_DIM.

    This is done to assert 256x256 dimensions at a minimum as cropping to those dimensions will be applied.
    """
    for record in candidate_records:
        if (record["decoded_ok"] and record["kept"]
                and min(record["width"], record["height"]) < cfg.MIN_NATIVE_DIM):
            exclude_record(record, "", 0,
                           f"too_small ({record['width']}x{record['height']})")

def deduplicate_within_class(candidate_records: list[ImageRecord]) -> None:
    """
    Within-class near-duplicate removal.

    All kept records grouped by dataset and class. A record is excluded if it's within DEDUPE_HAMMING_MAX
    of an image already kept.
    """
    class_groups: defaultdict[tuple[str, str], list[ImageRecord]] = defaultdict(list)
    for record in candidate_records:
        if record["kept"]:
            class_groups[(record["dataset"], record["class"])].append(record)

    for dataset_name, image_class in sorted(class_groups):
        members = sorted(class_groups[(dataset_name, image_class)],
                         key=lambda record: record["rel_path"])
        member_hashes = np.array([record["phash"] for record in members], dtype=np.uint64)

        neighbors: defaultdict[int, list[tuple[int, int]]] = defaultdict(list)
        for index_a, index_b, distance in near_duplicate_pairs(
                member_hashes, member_hashes, cfg.DEDUPE_HAMMING_MAX):
            if index_a != index_b:
                neighbors[index_a].append((index_b, distance))
                neighbors[index_b].append((index_a, distance))

        kept_indices: set[int] = set()
        for index, record in enumerate(members):
            kept_neighbor_collisions = [
                (distance, neighbor_index)
                for neighbor_index, distance in neighbors.get(index, [])
                if neighbor_index in kept_indices]
            if kept_neighbor_collisions:
                distance, nearest_kept_index = min(kept_neighbor_collisions)
                exclude_record(record, members[nearest_kept_index]["rel_path"],
                               distance, "duplicate")
            else:
                kept_indices.add(index)

def remove_cross_dataset_real_duplicates(coldstart_records: list[ImageRecord], genimage_records: list[ImageRecord]) -> None:
    """
    Make sure no image is in both the training sets and scored evaluation sets.

    A substrate real image within DEDUPE_HAMMING_MAX of a kept Nature (GenImage) real image is excluded from the substrate.
    """
    nature_real_records = [record for record in genimage_records
                           if record["class"] == "real" and record["kept"]]
    substrate_real_records = [record for record in coldstart_records
                              if record["class"] == "real" and record["kept"]]
    if not (nature_real_records and substrate_real_records):
        return

    substrate_hashes = np.array([record["phash"] for record in substrate_real_records],
                                dtype=np.uint64)
    nature_hashes = np.array([record["phash"] for record in nature_real_records],
                             dtype=np.uint64)
    for substrate_index, nature_index, distance in near_duplicate_pairs(
            substrate_hashes, nature_hashes, cfg.DEDUPE_HAMMING_MAX):
        nature_path = nature_real_records[nature_index]["rel_path"]
        exclude_record(substrate_real_records[substrate_index],
                       f"genimage/{nature_path}", distance, "cross_dataset_real_dup")

def remove_cross_class_duplicates(candidate_records: list[ImageRecord]) -> None:
    """
    A kept real x kept fake near-pair excludes both sides.
    """
    real_records = [record for record in candidate_records
                    if record["kept"] and record["class"] == "real"]
    fake_records = [record for record in candidate_records
                    if record["kept"] and record["class"] == "fake"]
    if not (real_records and fake_records):
        return

    real_hashes = np.array([record["phash"] for record in real_records], dtype=np.uint64)
    fake_hashes = np.array([record["phash"] for record in fake_records], dtype=np.uint64)
    for real_index, fake_index, distance in near_duplicate_pairs(
            real_hashes, fake_hashes, cfg.DEDUPE_HAMMING_MAX):
        exclude_record(real_records[real_index],
                       fake_records[fake_index]["rel_path"],
                       distance, "cross_class_dup")
        exclude_record(fake_records[fake_index],
                       real_records[real_index]["rel_path"],
                       distance, "cross_class_dup")

# Documented ledger
def write_outputs(all_records: list[ImageRecord], roster_notes: list[str]) -> None:
    """
    Write two artifacts for this stage:
        1. data_manifest.csv - the ledger: one row per unique image, kept or excluded.
        2. dataset_version.txt - the bookkeeping summary: counts, csv_sha256 hash, environment, etc.
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    ledger_path = OUTPUT_DIR / "data_manifest.csv"
    ledger_records = sorted(all_records, key=lambda record:
                            (record["dataset"], record["group"],
                             record["class"], record["rel_path"]))
    with open(ledger_path, "w", newline="", encoding="utf-8") as ledger_file:
        ledger_writer = csv.writer(ledger_file, lineterminator="\n")
        ledger_writer.writerow(LEDGER_COLUMNS)
        for record in ledger_records:
            ledger_writer.writerow([
                record["dataset"], record["group"], record["class"],
                record["rel_path"], record["width"], record["height"],
                record["format"], record["mode"], record["has_exif"],
                f"{record['phash']:016x}", record["kept"],
                record["excluded_reason"], record["dup_of"], record["dup_dist"]])

    num_kept = sum(record["kept"] for record in all_records)
    summary_lines = [
        "# Data Summary (population definition record)",
        f"generated_utc={datetime.now(UTC).isoformat()}",
        f"csv_sha256={hashlib.sha256(ledger_path.read_bytes()).hexdigest()}",
        f"rows={len(all_records)} kept={num_kept} excluded={len(all_records) - num_kept}",
        (f"Pins: MIN_NATIVE_DIM={cfg.MIN_NATIVE_DIM} DEDUPE={cfg.DEDUPE_HASH} "
        f"Hamming<={cfg.DEDUPE_HAMMING_MAX} COLDSTART_CELL_CAP={cfg.COLDSTART_CELL_CAP} "
        f"SPLIT_SEED={cfg.SPLIT_SEED}"),
        (f"Roster: {', '.join(cfg.SCORED_FAKE_FOLDERS)} + {cfg.REAL_FOLDER} "
        f"(BigGAN excluded)"),
        (f"Env: python {sys.version.split()[0]} pillow {PIL.__version__} "
        f"numpy {np.__version__} imagehash {getattr(imagehash, '__version__', 'n/a')}"),
        "Notes:" + "".join(f"\n  - {note}" for note in roster_notes),
    ]
    summary_path = OUTPUT_DIR / "dataset_version.txt"
    summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    print(f"Wrote {ledger_path}  rows={len(all_records)} kept={num_kept}")

# Driver
def main() -> None:
    """
    GenImage: roster -> measure -> size -> within-class -> cross-class.
    Cold-start substrate: roster -> cap -> measure -> size -> within-class -> cross-dataset reals -> cross-class.
    """
    frozen_default_dir = Path("outputs/finalized_data")
    if OUTPUT_DIR == frozen_default_dir and (OUTPUT_DIR / "data_manifest.csv").exists():
        sys.exit("Dataset creation is finished (frozen table present).")
    if not GENIMAGE_ROOT.is_dir() or not COLDSTART_ROOT.is_dir():
        sys.exit("Dataset root missing — check GENIMAGE_ROOT / COLDSTART_ROOT")

    # GenImage
    genimage_records, roster_notes = scan_genimage_candidates(GENIMAGE_ROOT)
    measure_all_candidates(genimage_records)
    apply_minimum_size_rule(genimage_records)
    deduplicate_within_class(genimage_records)
    remove_cross_class_duplicates(genimage_records)

    # Cold-start
    coldstart_records, scan_notes = scan_coldstart_candidates(COLDSTART_ROOT)
    roster_notes += scan_notes
    capped_records, num_capped = apply_substrate_cap(coldstart_records)
    coldstart_records = [record for record in coldstart_records if record["kept"]]
    if num_capped:
        roster_notes.append(
            f"Substrate cap: {num_capped} rows sampled out "
            f"(COLDSTART_CELL_CAP={cfg.COLDSTART_CELL_CAP} per category-class, "
            f"seeded, pre-measurement)")
    measure_all_candidates(coldstart_records)
    apply_minimum_size_rule(coldstart_records)
    deduplicate_within_class(coldstart_records)
    remove_cross_dataset_real_duplicates(coldstart_records, genimage_records)
    remove_cross_class_duplicates(coldstart_records)

    # Record
    write_outputs(genimage_records + coldstart_records + capped_records, roster_notes)


if __name__ == "__main__":
    main()
