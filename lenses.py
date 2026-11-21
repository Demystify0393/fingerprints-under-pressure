"""
lenses.py - The classical lenses

Reads the features manifest and fits five different regimes - the 3 family and one combined lens on the GenImage
regime, then the cold-start lens on the frozen substrate data. It then scores the per-cell AUC grid:

    4 primary lenses - spectrum / redidual / colour / combined, fit on GenImage train anchors
    24 LOGO refits - the same 4 lenses refit without each held out generator's train rows, scored on its cal and test fakes,
    and Nature's cal and test rows (Aim 1 from proposal).
    1 cold-start lens - the matching control. 94 feature classical fit on frozen substrate's train slice. Scored on GenImage
    cal and test rows as inference.

The frozen substrate is training-only. It's never scored, evaluated, or reported as a result.

Eval sets (AUC grid):

    train_insample - GenImage train
    cal_checkpoint - GenImage cal
    test_primary - GenImage test (RQ1's anchor answer and RQ3's curve source)
    fold_<group> - LOGO: lenses refit without group g's train rows, scored on g's cal and test fakes, and Nature's cal and
    test rows

Scores are logistic units. Empty score fields mean the lens isn't applied to that population.

Outputs:
    lenses_scores.csv - one row per (image, condition): identity and 5 scores
    lenses_auc.csv - one row per (lens, eval_set, condition): auc, n_real, n_fake
    lenses_version.txt - all 29 lens definitions, lenses_hash and env
"""

import csv
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

import config as cfg

# Constants
INPUT_FEATURES_PATH         = Path("outputs/features/features_manifest.csv")
INPUT_FEATURES_VERSION_PATH = Path("outputs/features/features_version.txt")
FEATURES_HASH_LINE_PREFIX   = "features_hash="
OUTPUT_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("outputs/lenses")

REAL_GROUPS      = {"Nature"}
LOGO_GROUPS      = ["ADM", "Midjourney", "VQDM", "glide",
                    "stable_diffusion_v_1_5", "wukong"]
COLDSTART_GROUPS = ["airplane", "bicycle", "bird"]
CLASS_VALUES     = {"real", "fake"}

SUBSTRATE_DATASET        = "coldstart"
SUBSTRATE_TRAIN_EXPECTED = 10_785
SUBSTRATE_CAL_EXPECTED   = 1_200

LENS_PARAMS  = {"C": 1.0, "solver": "lbfgs", "penalty": "l2",
                       "max_iter": 1000, "random_state": 0}
FLOAT_FORMAT = "{:.6f}"
EXPECTED_TOTAL_ROWS = 107_727

SPECTRUM_COLUMNS = [f"spec_ring_{ring:03d}" for ring in range(1, 65)] \
                   + ["spec_slope", "spec_hf_ratio"]
RESIDUAL_COLUMNS = [f"resid_{stat}_{channel}" for channel in ("r", "g", "b")
                    for stat in ("absmean", "std", "energy", "p99", "frac3sig")]
COLOUR_COLUMNS   = [f"colour_{channel}_{stat}" for channel in ("r", "g", "b")
                    for stat in ("mean", "std", "skew")] \
                   + ["colour_sat_mean", "colour_sat_std",
                      "colour_val_mean", "colour_val_std"]
COMBINED_COLUMNS = SPECTRUM_COLUMNS + RESIDUAL_COLUMNS + COLOUR_COLUMNS
LENS_FAMILIES = [("spectrum", SPECTRUM_COLUMNS), ("residual", RESIDUAL_COLUMNS),
                 ("colour", COLOUR_COLUMNS), ("combined", COMBINED_COLUMNS)]
assert [len(columns) for _, columns in LENS_FAMILIES] == [66, 15, 13, 94], \
    "family dimensions drifted"

ALL_LENS_NAMES = [name for name, _ in LENS_FAMILIES] + ["coldstart"]
SCORE_COLUMNS  = [f"score_{name}" for name in ALL_LENS_NAMES]

ALL_FEATURE_COLUMNS = SPECTRUM_COLUMNS + RESIDUAL_COLUMNS + COLOUR_COLUMNS
FEATURE_POSITION    = {column: index for index, column in enumerate(ALL_FEATURE_COLUMNS)}

IDENTITY_COLUMNS = ["dataset", "group", "class", "rel_path", "split", "coverage", "condition"]
SPLITS_EXPECTED     = ("train", "cal", "test")

# Helpers

def lens_positions(columns: list[str]) -> list[int]:
    return [FEATURE_POSITION[column] for column in columns]

def read_features_hash(version_file_path: Path) -> str:
    """
    Extract the features manifest's hash from features_version.txt.

    Force program exit if the file or the hash line is missing.
    """
    if not version_file_path.is_file():
        sys.exit(f"Features version not found: {version_file_path}")
    for line in version_file_path.read_text(encoding="utf-8").splitlines():
        if line.startswith(FEATURES_HASH_LINE_PREFIX):
            return line.split("=", 1)[1].strip()
    sys.exit(f"No {FEATURES_HASH_LINE_PREFIX} line in {version_file_path}")

def load_features_manifest(manifest_path: Path) -> tuple[list[str], list[dict]]:
    """
    Read the features manifest.

    Every row converted to a dictionary.
    Note that every value arrives as text, so have to convert numbers later.
    """
    if not manifest_path.is_file():
        sys.exit(f"Features manifest not found: {manifest_path}")
    with manifest_path.open(encoding="utf-8", newline="") as manifest_file:
        reader = csv.DictReader(manifest_file)
        header = list(reader.fieldnames or [])
        rows = list(reader)
    if not rows:
        sys.exit("Features manifest is empty")
    return header, rows

def environment_line() -> str:
    """
    The fitting environment.
    """
    return f"python {sys.version.split()[0]}, numpy {np.__version__}, scikit-learn {sklearn.__version__}"

def config_fingerprint() -> str:
    """
    SHA-256 hash over every pin in config.py.
    """
    # Return contents as a dict
    pins = {name: value for name, value in vars(cfg).items()
            if name.isupper() and not name.startswith("_")}
    ground_truth_json = json.dumps(pins, sort_keys=True, default=str)
    return f"sha256: {hashlib.sha256(ground_truth_json.encode("utf-8")).hexdigest()}"

def feature_matrix(rows: list[dict], columns: list[str]) -> np.ndarray:
    """
    Features are parsed from the manifest's .6f strings, never recalculated.

    One row per image, one column per feature.
    """
    print(f"Parsing {len(rows)} x {len(columns)} feature matrix")
    matrix = np.empty((len(rows), len(columns)), dtype=np.float64)
    for row_index, row in enumerate(rows):
        for column_index, column in enumerate(columns):
            # Convert text into a real number
            matrix[row_index, column_index] = float(row[column])
    if not np.isfinite(matrix).all():
        sys.exit("Infinite feature values in manifest")
    return matrix

def bank_condition_order(rows: list[dict]) -> list[str]:
    """
    Condition order from features.py bank: anchor first, then appearance order.
    """
    order: list[str] = []
    seen: set[str] = set()
    for row in rows:
        if row["condition"] not in seen:
            seen.add(row["condition"])
            order.append(row["condition"])
    if order[0] != "anchor":
        sys.exit(f"First condition in manifest is {order[0]}, expected anchor")
    return order

def check_structure(header: list[str], rows: list[dict]) -> None:
    """
    Structural audit before fitting - a clean exit before anything occurs if there is a mismatch.

    The expected numbers (pins) are derived from artifacts, so each number is verified and accounted for.
    """
    # Investigate overall dataset, from total rows to class values
    if len(rows) != EXPECTED_TOTAL_ROWS:
        sys.exit(f"Row count {len(rows)} != frozen {EXPECTED_TOTAL_ROWS}")
    missing_identity = [column for column in IDENTITY_COLUMNS if column not in header]
    missing_features = sorted({column for _, columns in LENS_FAMILIES for column in columns if column not in header})
    if missing_identity or missing_features:
        sys.exit(f"Header mismatch - missing identity {missing_identity}, missing features {missing_features}")
    splits = sorted({row["split"] for row in rows})
    if splits != sorted(SPLITS_EXPECTED):
        sys.exit(f"Split values {splits} != expected {sorted(SPLITS_EXPECTED)}")
    coverages = sorted({row["coverage"] for row in rows})
    if coverages != ["anchor_only", "full_bank"]:
        sys.exit(f"Coverage values {coverages} != expected ['anchor_only', 'full_bank']")
    class_values = sorted({row["class"] for row in rows})
    if set(class_values) - CLASS_VALUES:
        sys.exit(f"Unexpected class values {class_values} - labels bind to the class column")
    banked_train = sum(1 for row in rows if row["split"] == "train" and row["coverage"] == "full_bank")
    if banked_train:
        sys.exit(f"{banked_train} train rows have the full bank - fit data must be anchor_only")

    groups = sorted({row["group"] for row in rows})
    expected_groups = sorted({*REAL_GROUPS, *LOGO_GROUPS, *COLDSTART_GROUPS})
    if groups != expected_groups:
        sys.exit(f"Roster {groups} != roster artifact {expected_groups}")
    print(f"Roster: {len(groups)} groups = Nature, {len(LOGO_GROUPS)} generators, {len(COLDSTART_GROUPS)} coldstart classes, class values {class_values}")

    # Investigate GenImage
    genimage_train = [row for row in rows if row["dataset"] == "genimage" and row["split"] == "train"]
    if len(genimage_train) != 14_570:
        sys.exit(f"genimage train {len(genimage_train)} != frozen 14,570")
    for group in LOGO_GROUPS:
        n = sum(1 for row in genimage_train if row["group"] == group)
        if n != 1_750:
            sys.exit(f"{group} train {n} != frozen 1,750")
    nature_train = sum(1 for row in genimage_train if row["group"] == "Nature")
    if nature_train != 4_070:
        sys.exit(f"Nature train {nature_train} != frozen 4,070")
    for row in rows:
        if row["dataset"] == "genimage":
            expected_class = "real" if row["group"] == "Nature" else "fake"
            if row["class"] != expected_class:
                sys.exit(f"Genimage label mismatch at {row['group']}/{row['rel_path']}: class={row['class']}, expected {expected_class}")

    # Investigate anchors and LOGO groups
    for split, expected_anchor in (("cal", 2_081), ("test", 4_163)):
        n = sum(1 for row in rows if row["dataset"] == "genimage"
                and row["split"] == split and row["condition"] == "anchor")
        if n != expected_anchor:
            sys.exit(f"Genimage {split} anchor rows {n} != frozen {expected_anchor}")
    for group in LOGO_GROUPS:
        if not any(row["group"] == group and row["split"] in ("cal", "test") for row in rows):
            sys.exit(f"Fold group {group} has no scored rows")
    print("Genimage: train 14,570, cal anchor rows 2,081, test anchor rows 4,163")

    # Investigate cold start
    coldstart_rows = [row for row in rows if row["dataset"] == SUBSTRATE_DATASET]
    if len(coldstart_rows) != 11_985:
        sys.exit(f"Coldstart rows {len(coldstart_rows)} != frozen 11,985")
    if any(row["coverage"] != "anchor_only" for row in coldstart_rows):
        sys.exit("Coldstart rows must be anchor_only")
    if any(row["split"] == "test" for row in coldstart_rows):
        sys.exit("Coldstart rows must carry no test split")
    n_train = sum(1 for row in coldstart_rows if row["split"] == "train")
    n_cal   = sum(1 for row in coldstart_rows if row["split"] == "cal")
    if (n_train, n_cal) != (SUBSTRATE_TRAIN_EXPECTED, SUBSTRATE_CAL_EXPECTED):
        sys.exit(f"Coldstart slices {n_train}/{n_cal} != frozen {SUBSTRATE_TRAIN_EXPECTED}/{SUBSTRATE_CAL_EXPECTED}")
    for group in COLDSTART_GROUPS:
        group_rows = [row for row in coldstart_rows if row["group"] == group]
        if not any(row["split"] == "cal" for row in group_rows):
            sys.exit(f"Coldstart group {group} has no cal rows")
        print(f"Coldstart {group}: train {sum(1 for r in group_rows if r['split'] == 'train')} / cal {sum(1 for r in group_rows if r['split'] == 'cal')} labels {sorted({r['class'] for r in group_rows})}")
    print(f"Cold start substrate: fit regime {n_train}, cal slice {n_cal} (never scored or evaluated)")
