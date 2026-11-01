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
from collections.abc import Iterator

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

def near_duplicate_paris(hashes_left: np.ndarray, hashes_right: np.ndarray,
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
