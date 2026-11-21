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

import os

# Forces numpy and sklearn to use a single thread, so measured numbers are always the same
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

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

LENS_PARAMS  = {"C": 1.0, "solver": "lbfgs", "max_iter": 1000, "random_state": 0}
FLOAT_FORMAT = "{:.6f}"
EXPECTED_TOTAL_ROWS = 107_727

SPECTRUM_COLUMNS = [f"spec_ring_{ring:03d}" for ring in range(1, 65)] + ["spec_slope", "spec_hf_ratio"]
RESIDUAL_COLUMNS = [f"resid_{stat}_{channel}" for channel in ("r", "g", "b")
                    for stat in ("absmean", "std", "energy", "p99", "frac3sig")]
COLOUR_COLUMNS   = [f"colour_{channel}_{stat}" for channel in ("r", "g", "b")
                    for stat in ("mean", "std", "skew")] + ["colour_sat_mean", "colour_sat_std", "colour_val_mean", "colour_val_std"]
COMBINED_COLUMNS = SPECTRUM_COLUMNS + RESIDUAL_COLUMNS + COLOUR_COLUMNS
LENS_FAMILIES = [("spectrum", SPECTRUM_COLUMNS), ("residual", RESIDUAL_COLUMNS),
                 ("colour", COLOUR_COLUMNS), ("combined", COMBINED_COLUMNS)]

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

# Lens infrastructure

def fit_lenses(x_all: np.ndarray, fit_indices: np.ndarray, y_fit: np.ndarray) -> list[dict]:
    """
    The four lenses (classifiers) - a per-family StandardScaler (fit on the fit rows only), LogisticRegression with the pinned defaults.

    The lenses (one for each family and one combinatio of each family) are returned as a list.
    """
    lenses = []
    for lens_name, lens_columns in LENS_FAMILIES:
        # np.ix_ = get these rows and columns
        x_fit = x_all[np.ix_(fit_indices, lens_positions(lens_columns))]
        scaler = StandardScaler().fit(x_fit)
        model = LogisticRegression(**LENS_PARAMS).fit(scaler.transform(x_fit), y_fit)
        lenses.append({"name": lens_name, "columns": lens_columns,
                       "scaler": scaler, "model": model})
    return lenses

def score_rows(lenses: list[dict], x_all: np.ndarray, row_indices: np.ndarray) -> np.ndarray:
    """
    Each lens determines how fake an image looks and a number is returned per (image, lens).

    Logistic unit scores for the given rows, one column per lens. A lens with a Platt calibration means its AUROC is unchanged - calibration exists for operating point comparisons.
    """
    scores = np.empty((len(row_indices), len(lenses)), dtype=np.float64)
    for lens_index, lens in enumerate(lenses):
        transformed = lens["scaler"].transform(x_all[np.ix_(row_indices, lens_positions(lens["columns"]))])
        # Logistic unit
        logit = lens["model"].decision_function(transformed)
        # Platt for Platt calibration - only cold start has this
        if "platt" in lens:
            logit = lens["platt"].coef_[0][0] * logit + lens["platt"].intercept_[0]
        scores[:, lens_index] = logit
    return scores

def lens_definition(lens: dict) -> str:
    """
    Builds a JSON record for each lens that could be used to build it from scratch.

    Feature order, scaler, coefficients, pinned solver params - and the Platt coefficients when the lens carries them.
    """
    record = {
        "features": lens["columns"],
        "scaler_mean":  [float(value) for value in lens["scaler"].mean_],
        "scaler_scale": [float(value) for value in lens["scaler"].scale_],
        "coef": [float(value) for value in lens["model"].coef_[0]],
        "intercept": float(lens["model"].intercept_[0]),
        "params": LENS_PARAMS,
    }
    if "platt" in lens:
        record["platt_coef"] = float(lens["platt"].coef_[0][0])
        record["platt_intercept"] = float(lens["platt"].intercept_[0])
    return json.dumps(record, sort_keys=True)

def add_cells(cells: list[dict], skipped: list[str], lenses: list[dict], eval_name: str,
              row_indices: np.ndarray, score_matrix: np.ndarray, rows: list[dict],
              real_mask: np.ndarray, condition_rank: dict[str, int]) -> None:
    """
    For one evaluation set, it groups the rows by condition (anchor, jpeg_q90), and for every (lens, condition) pair computes one AUC number - plus how many real and fake images went into it.

    One cell per (lens, condition) where both classes are present within the eval set.
    """
    by_condition: dict[str, list[int]] = {}
    for position, row_index in enumerate(row_indices):
        by_condition.setdefault(rows[row_index]["condition"], []).append(position)
    for lens_index, lens in enumerate(lenses):
        for condition in sorted(by_condition, key=lambda c: condition_rank[c]):
            positions = by_condition[condition]
            absolute_rows = row_indices[positions]
            y = (~real_mask[absolute_rows]).astype(int)
            # A single class is present - no AUC exists
            if y.min() == y.max():
                skipped.append(f"{lens['name']}/{eval_name}/{condition}")
                continue
            cell_scores = score_matrix[absolute_rows, lens_index]
            if not np.isfinite(cell_scores).all():
                sys.exit(f"Non-finite scores for {lens['name']}/{eval_name}/{condition} - score matrix / eval mask mismatch")
            cells.append({"lens": lens["name"], "eval_set": eval_name,
                          "condition": condition,
                          "auc": float(roc_auc_score(y, cell_scores)),
                          "n_real": int((y == 0).sum()), "n_fake": int((y == 1).sum())})

def assert_integrity(cells: list[dict], skipped: list[str], fold_groups: list[str]) -> None:
    """
    Check finished grid against experimental design before hashing.

    Every lens scored the anchor condition on all three primary eval sets.
    Every LOGO fold produced at least one cell per lens.
    The cold-start lens has exactly 13 cells.
    Every AUC is between 0 and 1, and every cell has at least one real and one fake
    """
    cell_keys = {(cell["lens"], cell["eval_set"], cell["condition"]) for cell in cells}
    for lens_name, _ in LENS_FAMILIES:
        for eval_name in ("train_insample", "cal_checkpoint", "test_primary"):
            if (lens_name, eval_name, "anchor") not in cell_keys:
                sys.exit(f"Missing anchor cell for {lens_name}/{eval_name}")
        for fold_group in fold_groups:
            if not any(key[0] == lens_name and key[1] == f"fold_{fold_group}"
                       for key in cell_keys):
                sys.exit(f"Fold {fold_group} has no cells for lens {lens_name}")
    for eval_name in ("cal_checkpoint", "test_primary"):
        n = sum(1 for key in cell_keys if key[0] == "coldstart" and key[1] == eval_name)
        if n != 13:
            sys.exit(f"Coldstart {eval_name} cells {n} != 13")
    for key in cell_keys:
        if key[0] == "coldstart" and key[1] not in ("cal_checkpoint", "test_primary"):
            sys.exit(f"Coldstart lens has cells outside its scored populations: {key}")
    for cell in cells:
        if not 0.0 <= cell["auc"] <= 1.0:
            sys.exit(f"AUC out of range: {cell}")
        if cell["n_real"] < 1 or cell["n_fake"] < 1:
            sys.exit(f"Degenerate cell: {cell}")
    print(f"AUC grid: {len(cells)} cells written, {len(skipped)} skipped (single class present)")
    if skipped:
        print(f"Skipped: {skipped}")

# Output

def render_score(value: float) -> str:
    """
    Make sure NaN values don't make it into the CSV text.

    Empty string where a NaN value appears, .6f elsewhere.
    """
    return "" if np.isnan(value) else FLOAT_FORMAT.format(value)

def text_for_hashing(input_features_path: Path, features_hash: str, fingerprint: str,
                     environment: str, definition_lines: list[str], cells: list[dict],
                     rows: list[dict], score_matrix: np.ndarray) -> str:
    """
    The lenses' identity: All 29 lens definitions, every AUC cell, every scored row (tab-joined, in manifest order).

    Same features, config, and environment give the identical lenses_hash.
    """
    lines = [
        "# Lenses Manifest",
        f"input_features={input_features_path.as_posix()}",
        f"input_features_hash={features_hash}",
        f"features_config_fingerprint={fingerprint}",
        f"env={environment}",
    ] + definition_lines
    lines += [f"auc\t{cell['lens']}\t{cell['eval_set']}\t{cell['condition']}\t {FLOAT_FORMAT.format(cell['auc'])}\t{cell['n_real']}\t{cell['n_fake']}" for cell in cells]
    lines += ["\t".join([row[column] for column in IDENTITY_COLUMNS] + [render_score(value) for value in score_row]) for row, score_row in zip(rows, score_matrix)]
    return "\n".join(lines) + "\n"

def write_scores_csv(path: Path, rows: list[dict], score_matrix: np.ndarray) -> None:
    """
    Writes the CSV with one row per (image, condition) - the same 107,727 rows as the features manifest, in the same order (carrying the five lens scores).
    """
    with path.open("w", newline="", encoding="utf-8") as scores_file:
        writer = csv.writer(scores_file, lineterminator="\n")
        writer.writerow(IDENTITY_COLUMNS + SCORE_COLUMNS)
        for row, score_row in zip(rows, score_matrix):
            writer.writerow([row[column] for column in IDENTITY_COLUMNS]
                            + [render_score(value) for value in score_row])

def write_auc_csv(path: Path, cells: list[dict]) -> None:
    """
    Writes the grid - one row per AUC cell, with the same six columns add_cells put in each cell dict.
    """
    with path.open("w", newline="", encoding="utf-8") as auc_file:
        writer = csv.writer(auc_file, lineterminator="\n")
        writer.writerow(["lens", "eval_set", "condition", "auc", "n_real", "n_fake"])
        for cell in cells:
            writer.writerow([cell["lens"], cell["eval_set"], cell["condition"], FLOAT_FORMAT.format(cell["auc"]), cell["n_real"], cell["n_fake"]])

def write_version(version_path: Path, input_features_path: Path, features_hash: str,
                  fingerprint: str, environment: str, definition_lines: list[str],
                  num_rows: int, num_cells: int, lenses_hash: str) -> None:
    """
    The next provenance record in the chain.
    """
    lines = [
        "# Lenses Manifest",
        f"generated_utc={datetime.now(UTC).isoformat()}",
        f"input_features={input_features_path.as_posix()}",
        f"input_features_hash={features_hash}",
        f"features_config_fingerprint={fingerprint}",
        f"env={environment}",
    ] + definition_lines + [
        f"lenses_hash=sha256:{lenses_hash}",
        f"version={lenses_hash}",
        f"rows={num_rows} auc_cells={num_cells} lenses={len(ALL_LENS_NAMES)}, fits={len(LENS_FAMILIES)} primary + {len(LOGO_GROUPS) * len(LENS_FAMILIES)} fold refits + 1 cold_start",
    ]
    version_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

# Driver

def main() -> None:
    """
    Load features -> structural audit -> fit 4 primary lenses on genimage train anchors -> fit the cold-start lens
    on substrate train + Platt on substrate cal -> score every row -> refit 4 x 6 LOGO fold lenses -> freeze the AUC grid under hash.
    """
    scores_path  = OUTPUT_DIR / "lenses_scores.csv"
    auc_path     = OUTPUT_DIR / "lenses_auc.csv"
    version_path = OUTPUT_DIR / "lenses_version.txt"
    # Prevent the frozen outputs from being overwritten
    # for output_path in (scores_path, auc_path, version_path):
    #     if output_path.exists():
    #         sys.exit(f"{output_path.name} exists. Exiting program")

    # Fetching required details
    environment = environment_line()
    print(f"Env: {environment}")
    features_hash = read_features_hash(INPUT_FEATURES_VERSION_PATH)
    header, rows = load_features_manifest(INPUT_FEATURES_PATH)
    print(f"Input features: {INPUT_FEATURES_PATH}, Rows: {len(rows)},  Hash: {features_hash}")

    fold_groups = LOGO_GROUPS
    check_structure(header, rows)
    condition_order = bank_condition_order(rows)
    print(f"Bank order ({len(condition_order)}): {', '.join(condition_order)}")
    print(f"Lens families: {len(LENS_FAMILIES)} primary, {len(LOGO_GROUPS)} x {len(LENS_FAMILIES)} LOGO refits and cold-start")

    # Numbers and masks
    x_all = feature_matrix(rows, ALL_FEATURE_COLUMNS)
    class_of   = np.array([row["class"] for row in rows])
    dataset_of = np.array([row["dataset"] for row in rows])
    group_of   = np.array([row["group"] for row in rows])
    split_of   = np.array([row["split"] for row in rows])
    real_mask  = class_of == "real"
    # Fake = 1
    y_all      = (~real_mask).astype(int)
    train_mask  = (split_of == "train") & (dataset_of == "genimage")
    scored_mask = (split_of == "cal") | (split_of == "test")
    condition_rank = {condition: position for position, condition in enumerate(condition_order)}

    cells: list[dict] = []
    skipped: list[str] = []
    definition_lines: list[str] = []

    # Fit lens families on all genimage train anchors, score every genimage row
    train_indices = np.where(train_mask)[0]
    print(f"Fitting primary lenses on {len(train_indices)} train anchors")
    primary_lenses = fit_lenses(x_all, train_indices, y_all[train_indices])
    definition_lines += [f"lens={lens['name']}, fit=primary definition={lens_definition(lens)}" for lens in primary_lenses]

    # Cold start lens - fit on substrate train only, Platt calibrate on substrate cal only, then score on GenImage cal and test as inference
    substrate_train_idx = np.where((dataset_of == SUBSTRATE_DATASET) & (split_of == "train"))[0]
    substrate_cal_idx   = np.where((dataset_of == SUBSTRATE_DATASET) & (split_of == "cal"))[0]
    if len(substrate_train_idx) != SUBSTRATE_TRAIN_EXPECTED or len(substrate_cal_idx) != SUBSTRATE_CAL_EXPECTED:
        sys.exit(f"Substrate slices {len(substrate_train_idx)}/{len(substrate_cal_idx)} != frozen {SUBSTRATE_TRAIN_EXPECTED}/{SUBSTRATE_CAL_EXPECTED}")
    print(f"Cold-start lens: fit {len(substrate_train_idx)}, Platt-calibrate {len(substrate_cal_idx)}")
    cs_x = x_all[np.ix_(substrate_train_idx, lens_positions(COMBINED_COLUMNS))]
    cs_scaler = StandardScaler().fit(cs_x)
    cs_model = LogisticRegression(**LENS_PARAMS).fit(cs_scaler.transform(cs_x), y_all[substrate_train_idx])
    cs_logits_cal = cs_model.decision_function(cs_scaler.transform(x_all[np.ix_(substrate_cal_idx, lens_positions(COMBINED_COLUMNS))]))
    cs_platt = LogisticRegression(**LENS_PARAMS).fit(cs_logits_cal.reshape(-1, 1), y_all[substrate_cal_idx])
    coldstart_lens = {"name": "coldstart", "columns": COMBINED_COLUMNS, "scaler": cs_scaler, "model": cs_model, "platt": cs_platt}
    definition_lines.append(f"lens=coldstart, fit=substrate, definition={lens_definition(coldstart_lens)}")

    # Score matrix: 4 primary columns for every genimage row, the cold-start column for scored genimage rows only. nan = lens not applied to this population (the substrate is never scored).
    genimage_indices = np.where(dataset_of == "genimage")[0]
    scored_genimage_indices = np.where((dataset_of == "genimage") & scored_mask)[0]
    score_matrix = np.full((len(rows), 5), np.nan)
    score_matrix[np.ix_(genimage_indices, range(4))] = score_rows(primary_lenses, x_all, genimage_indices)
    score_matrix[scored_genimage_indices, 4] = score_rows([coldstart_lens], x_all, scored_genimage_indices)[:, 0]
    if not np.isfinite(score_matrix[np.ix_(genimage_indices, range(4))]).all():
        sys.exit("Non-finite primary lens scores")
    if not np.isfinite(score_matrix[scored_genimage_indices, 4]).all():
        sys.exit("Non-finite cold-start lens scores")

    # Primary eval sets: GenImage only (the substrate is not an evaluation population)
    all_lenses = primary_lenses + [coldstart_lens]
    for eval_name, mask, lenses in (
            ("train_insample", train_mask, primary_lenses),
            ("cal_checkpoint", (split_of == "cal") & (dataset_of == "genimage"), all_lenses),
            ("test_primary",   (split_of == "test") & (dataset_of == "genimage"), all_lenses)):
        add_cells(cells, skipped, lenses, eval_name, np.where(mask)[0], score_matrix, rows, real_mask, condition_rank)

    # LOGO folds: refit without the held-out generator's train rows, score its cal and test fakes plus the real group's cal and test rows (GenImage only - the cold-start lens does not participate)
    for fold_group in fold_groups:
        fit_indices = np.where(train_mask & (group_of != fold_group))[0]
        fold_row_indices = np.where((dataset_of == "genimage") & scored_mask & ((group_of == fold_group) | real_mask))[0]
        print(f"Folding {fold_group}: fit {len(fit_indices)}, score {len(fold_row_indices)} rows", end=" ")
        fold_lenses = fit_lenses(x_all, fit_indices, y_all[fit_indices])
        fold_scores_full = np.full((len(rows), len(LENS_FAMILIES)), np.nan)
        fold_scores_full[fold_row_indices] = score_rows(fold_lenses, x_all, fold_row_indices)
        definition_lines += [f"lens={lens['name']}, fit=fold_{fold_group}, definition={lens_definition(lens)}" for lens in fold_lenses]
        add_cells(cells, skipped, fold_lenses, f"fold_{fold_group}", fold_row_indices,
                  fold_scores_full, rows, real_mask, condition_rank)

        print("Done")

    assert_integrity(cells, skipped, fold_groups)

    # RQ1 numbers
    anchor_auc = {(cell["lens"], cell["eval_set"]): cell["auc"]
                  for cell in cells if cell["condition"] == "anchor"}
    display_lenses = LENS_FAMILIES + [("coldstart", COMBINED_COLUMNS)]
    eval_names = ["train_insample", "cal_checkpoint", "test_primary"] + [f"fold_{group}" for group in fold_groups]
    print("\nAnchor condition AUCs (fake-positive):")
    print("eval_set".ljust(20) + "".join(name.rjust(10) for name, _ in display_lenses))
    for eval_name in eval_names:
        line = eval_name.ljust(20)
        for lens_name, _ in display_lenses:
            value = anchor_auc.get((lens_name, eval_name))
            line += f"{value:10.4f}" if value is not None else f"{'n/a':>10}"
        print(line)

    fingerprint = config_fingerprint()
    canonical_text = text_for_hashing(INPUT_FEATURES_PATH, features_hash, fingerprint,
                                      environment, definition_lines, cells, rows, score_matrix)
    lenses_hash = hashlib.sha256(canonical_text.encode("utf-8")).hexdigest()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    write_scores_csv(scores_path, rows, score_matrix)
    write_auc_csv(auc_path, cells)
    write_version(version_path, INPUT_FEATURES_PATH, features_hash, fingerprint,
                  environment, definition_lines, len(rows), len(cells), lenses_hash)

    print(f"\nWrote {scores_path}")
    print(f"Wrote {auc_path}")
    print(f"Wrote {version_path}")
    print(f"Version: {lenses_hash}")

if __name__ == "__main__":
    main()
