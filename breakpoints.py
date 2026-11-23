"""
breakpoints.py - Survival curves and the breakpoint race.

Reads the lenses AUC grid and computes, for every lens population and degradation family,
the survival curve across the degradation intervals and the breakpoint:

    breakpoint - the first degradation ladder interval whose AUC drops strictly below the population's own anchor AUC minus delta.
    deltas - 0.05 / 0.10 / 0.15 (0.10 primary)

Data populations:
    cal_checkpoint, test_primary - 5 lenses (4 primary, cold-start), full 13-condition bank
    fold_<generator> - 6 LOGO folds, 4 primary lenses, full bank
    train_insample  - anchor-only, no degradation intervals exist there, so it is excluded from curves by design

Degradation families (jpeg / blur / resize) and interval order are derived from the output files previously created.

Combined (the learned band) vs cold-start (the GAN regime) per family, with the LOGO fold spread of the band as the third point.

Outputs (default outputs/breakpoints/):
    breakpoints_curves.csv - one row per (population, lens, family, point):
        rung_index 0 = the anchor reference, 1-4 = rungs (degradation ladder rung), condition, auc, delta_from_anchor, n_real, n_fake
    breakpoints.csv - one row per (population, lens, family, delta):
        anchor_auc, breakpoint (condition or "none"), rung_index, auc_at_breakpoint
    breakpoints_version.txt - provenance, derived bank, breakpoints_hash, env
"""

import csv
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import sklearn

import config as cfg

# Constants

INPUT_AUC_PATH = Path("outputs/lenses/lenses_auc.csv")
INPUT_VERSION_PATH = Path("outputs/lenses/lenses_version.txt")
LENSES_HASH_LINE_PREFIX = "lenses_hash="
OUTPUT_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("outputs/breakpoints")

BREAKPOINT_DELTAS = (0.05, 0.10, 0.15)
DELTA_PRIMARY = 0.10
# Used in hashed file
RULE_LINE = ("Rule: breakpoint = first degradation ladder rung (severity order) with auc < anchor_auc - delta, anchor = the population's own anchor cell, deltas 0.05/0.10/0.15 (primary 0.10)")
NEAR_CHANCE_ANCHOR = 0.60

# From lenses.py
EXPECTED_TOTAL_CELLS = 446
PRIMARY_LENS_NAMES = ["spectrum", "residual", "colour", "combined"]
ALL_LENS_NAMES = PRIMARY_LENS_NAMES + ["coldstart"]
EXPECTED_COUNTS = {
    "train_insample": (10_500, 4_070),
    "cal_checkpoint": (1_500, 581),
    "test_primary":   (3_000, 1_163),
}
FOLD_EXPECTED_COUNTS = (750, 1_744)
EXPECTED_CURVE_ROWS = 510
EXPECTED_BREAKPOINT_ROWS = 306

FLOAT_FORMAT = "{:.6f}"

# Helper functions

def environment_line() -> str:
    """
    The environment.
    """
    return f"python {sys.version.split()[0]} numpy {np.__version__} scikit-learn {sklearn.__version__}"

def config_fingerprint() -> str:
    """
    SHA-256 hash over every pin in config.py (same as the previous stages).
    """
    pins = {name: value for name, value in vars(cfg).items()
            if name.isupper() and not name.startswith("_")}
    ground_truth_json = json.dumps(pins, sort_keys=True, default=str)
    return f"sha256: {hashlib.sha256(ground_truth_json.encode("utf-8")).hexdigest()}"

def read_lenses_hash(version_file_path: Path) -> str:
    """
    Extract the lenses hash from lenses_version.txt.
    """
    if not version_file_path.is_file():
        sys.exit(f"Lenses version not found: {version_file_path}")
    for line in version_file_path.read_text(encoding="utf-8").splitlines():
        if line.startswith(LENSES_HASH_LINE_PREFIX):
            return line.split("=", 1)[1].strip()
    sys.exit(f"No {LENSES_HASH_LINE_PREFIX} line in {version_file_path}")

def load_auc_grid(auc_path: Path) -> tuple[dict, list[str], dict[str, list[str]]]:
    """
    Read the AUC grid (lenses_auc.csv - 446 rows) into a keyed dict, preserving first appearance order for the bank (conditions) and per population lens order.
    """
    if not auc_path.is_file():
        sys.exit(f"Lenses AUC grid not found: {auc_path}")

    expected_header = ["lens", "eval_set", "condition", "auc", "n_real", "n_fake"]
    cells: dict[tuple[str, str, str], dict] = {}
    condition_order: list[str] = []
    lens_order: dict[str, list[str]] = {}
    seen_conditions: set[str] = set()

    with auc_path.open(encoding="utf-8", newline="") as auc_file:
        reader = csv.DictReader(auc_file)
        header = list(reader.fieldnames or [])

        if header != expected_header:
            sys.exit(f"AUC header {header} != frozen {expected_header}")
        for row in reader:
            key = (row["lens"], row["eval_set"], row["condition"])
            if key in cells:
                sys.exit(f"Duplicate AUC cell: {key}")
            auc = float(row["auc"])
            if not 0.0 <= auc <= 1.0:
                sys.exit(f"AUC out of range: {key} = {row['auc']}")
            n_real = int(row["n_real"])
            n_fake = int(row["n_fake"])
            if n_real < 1 or n_fake < 1:
                sys.exit(f"Degenerate cell (empty class): {key}")
            cells[key] = {"auc": auc, "n_real": n_real, "n_fake": n_fake}
            if row["condition"] not in seen_conditions:
                seen_conditions.add(row["condition"])
                condition_order.append(row["condition"])
            population = row["eval_set"]
            if population not in lens_order:
                lens_order[population] = []
            if row["lens"] not in lens_order[population]:
                lens_order[population].append(row["lens"])

    if not cells:
        sys.exit("AUC grid is empty")
    if condition_order[0] != "anchor":
        sys.exit(f"First condition in grid is {condition_order[0]}, expected anchor")
    return cells, condition_order, lens_order

def audit_grid(cells: dict, condition_order: list[str],
               lens_order: dict[str, list[str]]) -> dict:
    """
    The audit - determine there's no mismatch in values before curves are drawn.

    Returns the derived structures: bank rungs, families in bank order, fold order, and the per population lens order.
    """
    if len(cells) != EXPECTED_TOTAL_CELLS:
        sys.exit(f"Cell count {len(cells)} != frozen {EXPECTED_TOTAL_CELLS}")

    # Partitioned populations (by prefix)
    eval_sets = sorted(lens_order)
    if "train_insample" not in eval_sets:
        sys.exit("train_insample missing from the grid")
    non_fold = sorted(e for e in eval_sets if not e.startswith("fold_"))
    if non_fold != ["cal_checkpoint", "test_primary", "train_insample"]:
        sys.exit(f"Non-fold eval sets {non_fold} != ['cal_checkpoint', 'test_primary', 'train_insample']")
    fold_order = [e for e in lens_order if e.startswith("fold_")]
    if len(fold_order) != 6:
        sys.exit(f"Fold eval sets {len(fold_order)} != 6 LOGO folds")

    # Bank and families derived from ladder rung (interval) names
    bank = condition_order[1:]
    if len(bank) != 12:
        sys.exit(f"Rung count {len(bank)} != 12 (3 families x 4 rungs)")
    families: dict[str, list[str]] = {}
    for condition in bank:
        families.setdefault(condition.rsplit("_", 1)[0], []).append(condition)
    if sorted(families) != ["blur", "jpeg", "resize"]:
        sys.exit(f"Derived families {sorted(families)} != ['blur', 'jpeg', 'resize']")
    for family, rungs in families.items():
        if len(rungs) != 4:
            sys.exit(f"Family {family} has {len(rungs)} rungs != 4")

    # Inventory per population
    full_bank_conditions = ["anchor"] + bank
    for eval_set, expected_cells, expected_lenses, expected_conditions in (
            ("train_insample", 4,  PRIMARY_LENS_NAMES, ["anchor"]),
            ("cal_checkpoint", 65, ALL_LENS_NAMES,     full_bank_conditions),
            ("test_primary",   65, ALL_LENS_NAMES,     full_bank_conditions)):
        population_cells = {key: value for key, value in cells.items() if key[1] == eval_set}

        if len(population_cells) != expected_cells:
            sys.exit(f"{eval_set} cells {len(population_cells)} != frozen {expected_cells}")
        if sorted({key[0] for key in population_cells}) != sorted(expected_lenses):
            sys.exit(f"{eval_set} lens set != frozen {sorted(expected_lenses)}")
        if sorted({key[2] for key in population_cells}) != sorted(expected_conditions):
            sys.exit(f"{eval_set} condition set != frozen")

    # Per condition counts
    for fold_eval_set in fold_order:
        population_cells = {key: value for key, value in cells.items() if key[1] == fold_eval_set}
        if len(population_cells) != 52:
            sys.exit(f"{fold_eval_set} cells {len(population_cells)} != 52 (4 lenses x 13)")
        if sorted({key[0] for key in population_cells}) != sorted(PRIMARY_LENS_NAMES):
            sys.exit(f"{fold_eval_set} lens set != frozen {sorted(PRIMARY_LENS_NAMES)}")
        if sorted({key[2] for key in population_cells}) != sorted(full_bank_conditions):
            sys.exit(f"{fold_eval_set} condition set != frozen")

    for eval_set in ("train_insample", "cal_checkpoint", "test_primary"):
        conditions = ["anchor"] if eval_set == "train_insample" else full_bank_conditions
        expected_fake, expected_real = EXPECTED_COUNTS[eval_set]
        for condition in conditions:
            counts = {(value["n_fake"], value["n_real"]) for key, value in cells.items()
                      if key[1] == eval_set and key[2] == condition}
            if len(counts) != 1:
                sys.exit(f"{eval_set}/{condition}: lenses disagree on population counts {counts}")
            n_fake, n_real = counts.pop()
            if (n_fake, n_real) != (expected_fake, expected_real):
                sys.exit(f"{eval_set}/{condition}: n_fake/n_real {n_fake}/{n_real} != {expected_fake}/{expected_real}")
    for fold_eval_set in fold_order:
        for condition in full_bank_conditions:
            counts = {(value["n_fake"], value["n_real"]) for key, value in cells.items()
                      if key[1] == fold_eval_set and key[2] == condition}
            if len(counts) != 1:
                sys.exit(f"{fold_eval_set}/{condition}: lenses disagree on population counts {counts}")
            if counts.pop() != FOLD_EXPECTED_COUNTS:
                sys.exit(f"{fold_eval_set}/{condition}: counts != {FOLD_EXPECTED_COUNTS}")

    print(f"Grid audit: {len(cells)} cells, lenses {sorted(ALL_LENS_NAMES)}")
    print("Bank: anchor " + " | ".join(f"{family}: {', '.join(rungs)}" for family, rungs in families.items()))
    print(f"Fold order: {', '.join(fold_order)}")
    return {"bank": bank, "families": families, "fold_order": fold_order, "lens_order": lens_order}

def compute_curves_and_breakpoints(cells: dict, derived: dict) -> tuple[list[dict], list[dict]]:
    """
    Walk the family's degradation intervals in severity order.

    The breakpoint is the first interval whose AUC drops strictly below the population's own anchor AUC minus delta.
    """
    curve_rows: list[dict] = []
    breakpoint_rows: list[dict] = []
    populations = ["cal_checkpoint", "test_primary"] + derived["fold_order"]
    for eval_set in populations:
        for lens in derived["lens_order"][eval_set]:
            anchor_auc = cells[(lens, eval_set, "anchor")]["auc"]
            for family, rungs in derived["families"].items():
                for rung_index, condition in [(0, "anchor")] + list(enumerate(rungs, start=1)):
                    cell = cells[(lens, eval_set, condition)]
                    curve_rows.append({"population": eval_set, "lens": lens, "family": family,
                                       "rung_index": rung_index, "condition": condition,
                                       "auc": cell["auc"],
                                       "delta_from_anchor": cell["auc"] - anchor_auc,
                                       "n_real": cell["n_real"], "n_fake": cell["n_fake"]})
                # Breakpoint search (3 per family)
                for delta in BREAKPOINT_DELTAS:
                    threshold = anchor_auc - delta
                    hit = next(((index, condition) for index, condition in
                                enumerate(rungs, start=1)
                                if cells[(lens, eval_set, condition)]["auc"] < threshold), None)
                    breakpoint_rows.append({
                        "population": eval_set, "lens": lens, "family": family,
                        "delta": delta, "anchor_auc": anchor_auc,
                        "breakpoint": hit[1] if hit else "none",
                        "rung_index": hit[0] if hit else "none",
                        "auc_at_breakpoint": cells[(lens, eval_set, hit[1])]["auc"] if hit else None})
    if len(curve_rows) != EXPECTED_CURVE_ROWS:
        sys.exit(f"Curve rows {len(curve_rows)} != frozen {EXPECTED_CURVE_ROWS}")
    if len(breakpoint_rows) != EXPECTED_BREAKPOINT_ROWS:
        sys.exit(f"Breakpoint rows {len(breakpoint_rows)} != frozen {EXPECTED_BREAKPOINT_ROWS}")
    return curve_rows, breakpoint_rows

def report(cells: dict, derived: dict, curve_rows: list[dict],
           breakpoint_rows: list[dict]) -> None:
    """
    The breakpoint matrix, the race, the delta-sensitivity reading, curve stability between cal and test, and the
    two informational flags (inversions, near-chance anchors).
    """
    populations = ["cal_checkpoint", "test_primary"] + derived["fold_order"]

    # Keeps those whose own anchor AUC is below NEAR_CHANCE_ANCHOR = 0.60
    near_chance = sorted(((eval_set, lens, cells[(lens, eval_set, "anchor")]["auc"])
                          for eval_set in populations
                          for lens in derived["lens_order"][eval_set]
                          if cells[(lens, eval_set, "anchor")]["auc"] < NEAR_CHANCE_ANCHOR),
                         key=lambda item: item[2])
    if near_chance:
        listing = ", ".join(f"{eval_set}/{lens} {auc:.4f}" for eval_set, lens, auc in near_chance)
        print(f"\nAnchors below {NEAR_CHANCE_ANCHOR:.2f} (near chance): {listing}")

    # Breakpoint matrix
    primary = {(row["lens"], row["family"]): row for row in breakpoint_rows
               if row["population"] == "test_primary" and row["delta"] == DELTA_PRIMARY}
    print(f"\nBreakpoints on test_primary (delta={DELTA_PRIMARY:.2f}, anchor -> first interval below anchor delta):")
    print("lens".ljust(10) + "".join(family.ljust(20) for family in derived["families"]))
    for lens in derived["lens_order"]["test_primary"]:
        line = lens.ljust(12)
        for family in derived["families"]:
            row = primary[(lens, family)]
            line += f"{row['anchor_auc']:.4f} -> {row['breakpoint']}".ljust(24)
        print(line)

    print(f"\nThe race (delta={DELTA_PRIMARY:.2f}, test_primary): band vs GAN regime, band's fold spread")
    # Breakpoint score race
    for family in derived["families"]:
        band = primary[("combined", family)]
        diet = primary[("coldstart", family)]
        fold_rows = [row for row in breakpoint_rows
                     if row["population"].startswith("fold_") and row["lens"] == "combined"
                     and row["family"] == family and row["delta"] == DELTA_PRIMARY]
        present = [row for row in fold_rows if row["breakpoint"] != "none"]
        if present:
            spread = (f"{min(present, key=lambda r: r['rung_index'])['breakpoint']}.."
                      f"{max(present, key=lambda r: r['rung_index'])['breakpoint']}")
            if len(present) < len(fold_rows):
                spread += f" (+{len(fold_rows) - len(present)} fold none)"
        else:
            spread = "none across all 6 folds"
        print(f"{family} combined {band['anchor_auc']:.4f} -> {band['breakpoint']}, coldstart {diet['anchor_auc']:.4f} -> {diet['breakpoint']} fold combined {spread}")

    print("\nDelta sensitivity:")
    for delta in BREAKPOINT_DELTAS:
        n = sum(1 for row in breakpoint_rows
                if row["delta"] == delta and row["breakpoint"] != "none")
        marker = " (primary)" if delta == DELTA_PRIMARY else ""
        print(f"delta={delta:.2f}: {n:3d}/102{marker}")

    # Curve stability, cal vs. test
    def bp_at(population: str, lens: str, family: str) -> str:
        return next(row["breakpoint"] for row in breakpoint_rows
                    if row["population"] == population and row["lens"] == lens
                    and row["family"] == family and row["delta"] == DELTA_PRIMARY)
    stability = sum(1 for lens in derived["lens_order"]["test_primary"]
                    for family in derived["families"]
                    if bp_at("cal_checkpoint", lens, family) != bp_at("test_primary", lens, family))
    print(f"Curve stability: {stability}/15 (lens, family) combos break at different intervals on cal vs test (delta={DELTA_PRIMARY:.2f})")

    # Inversion at possible deltas
    inversions = [row for row in curve_rows if row["rung_index"] > 0
                  and row["delta_from_anchor"] > 0]
    if inversions:
        examples = ", ".join(f"{row['population']}/{row['lens']}/{row['condition']} "
                             f"+{row['delta_from_anchor']:.4f}" for row in inversions[:6])
        print(f"\nInversions (rung AUC above anchor): {len(inversions)}/{sum(1 for r in curve_rows if r['rung_index'] > 0)} interval points. ex. {examples}")

# Output

def bank_line(derived: dict) -> str:
    return "bank=" + "|".join(f"{family}:{','.join(rungs)}" for family, rungs in derived["families"].items())

def folds_line(derived: dict) -> str:
    return "folds=" + ",".join(derived["fold_order"])

def text_for_hashing(input_auc_path: Path, lenses_hash: str, fingerprint: str,
                     environment: str, derived: dict,
                     curve_rows: list[dict], breakpoint_rows: list[dict]) -> str:
    """
    The breakpoints' identity.
    """
    lines = [
        "# Breakpoints Manifest",
        f"input_lenses={input_auc_path.as_posix()}",
        f"input_lenses_hash={lenses_hash}",
        f"features_config_fingerprint={fingerprint}",
        f"env={environment}",
        RULE_LINE,
        bank_line(derived),
        folds_line(derived),
    ]
    lines += ["curve\t" + "\t".join([
        row["population"], row["lens"], row["family"], str(row["rung_index"]),
        row["condition"], FLOAT_FORMAT.format(row["auc"]),
        FLOAT_FORMAT.format(row["delta_from_anchor"]),
        str(row["n_real"]), str(row["n_fake"])]) for row in curve_rows]
    lines += ["bp\t" + "\t".join([
        row["population"], row["lens"], row["family"], f"{row['delta']:.2f}",
        FLOAT_FORMAT.format(row["anchor_auc"]), row["breakpoint"], str(row["rung_index"]),
        "" if row["auc_at_breakpoint"] is None
        else FLOAT_FORMAT.format(row["auc_at_breakpoint"])]) for row in breakpoint_rows]
    return "\n".join(lines) + "\n"

def write_curves_csv(path: Path, curve_rows: list[dict]) -> None:
    """
    The survival curves.
    """
    with path.open("w", newline="", encoding="utf-8") as curves_file:
        writer = csv.writer(curves_file, lineterminator="\n")
        writer.writerow(["population", "lens", "family", "rung_index", "condition",
                         "auc", "delta_from_anchor", "n_real", "n_fake"])
        for row in curve_rows:
            writer.writerow([row["population"], row["lens"], row["family"], row["rung_index"],
                             row["condition"], FLOAT_FORMAT.format(row["auc"]),
                             FLOAT_FORMAT.format(row["delta_from_anchor"]),
                             row["n_real"], row["n_fake"]])

def write_breakpoints_csv(path: Path, breakpoint_rows: list[dict]) -> None:
    """
    The breakpoint outputs - one row per (population, lens, family, delta).
    """
    with path.open("w", newline="", encoding="utf-8") as breakpoints_file:
        writer = csv.writer(breakpoints_file, lineterminator="\n")
        writer.writerow(["population", "lens", "family", "delta", "anchor_auc",
                         "breakpoint", "rung_index", "auc_at_breakpoint"])
        for row in breakpoint_rows:
            writer.writerow([row["population"], row["lens"], row["family"],
                             f"{row['delta']:.2f}", FLOAT_FORMAT.format(row["anchor_auc"]),
                             row["breakpoint"], row["rung_index"],
                             "" if row["auc_at_breakpoint"] is None
                             else FLOAT_FORMAT.format(row["auc_at_breakpoint"])])

def write_version(version_path: Path, input_auc_path: Path, lenses_hash: str,
                  fingerprint: str, environment: str, derived: dict,
                  num_curves: int, num_breakpoints: int, breakpoints_hash: str) -> None:
    """
    Provenance record.
    """
    lines = [
        "# Breakpoints Manifest",
        f"generated_utc={datetime.now(UTC).isoformat()}",
        f"input_lenses={input_auc_path.as_posix()}",
        f"input_lenses_hash={lenses_hash}",
        f"features_config_fingerprint={fingerprint}",
        f"env={environment}",
        RULE_LINE,
        bank_line(derived),
        folds_line(derived),
        f"breakpoints_hash=sha256:{breakpoints_hash}",
        f"version={breakpoints_hash}",
        f"curve_rows={num_curves} breakpoint_rows={num_breakpoints} populations=2 primary, {len(derived['fold_order'])} folds",
    ]
    version_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

# Driver

def main() -> None:
    """
    Read the grid -> provenance pin -> structural audit (number asserts, bank/family derivation) -> survival curves and breakpoints -> console race report -> freeze under hash.
    """
    curves_path      = OUTPUT_DIR / "breakpoints_curves.csv"
    breakpoints_path = OUTPUT_DIR / "breakpoints.csv"
    version_path     = OUTPUT_DIR / "breakpoints_version.txt"

    environment = environment_line()
    print(f"Env: {environment}")
    lenses_hash = read_lenses_hash(INPUT_VERSION_PATH)
    print(f"Input grid: {INPUT_AUC_PATH}  lenses_hash: {lenses_hash}")
    cells, condition_order, lens_order = load_auc_grid(INPUT_AUC_PATH)
    derived = audit_grid(cells, condition_order, lens_order)

    curve_rows, breakpoint_rows = compute_curves_and_breakpoints(cells, derived)
    report(cells, derived, curve_rows, breakpoint_rows)

    fingerprint = config_fingerprint()
    canonical_text = text_for_hashing(INPUT_AUC_PATH, lenses_hash, fingerprint,
                                      environment, derived, curve_rows, breakpoint_rows)
    breakpoints_hash = hashlib.sha256(canonical_text.encode("utf-8")).hexdigest()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    write_curves_csv(curves_path, curve_rows)
    write_breakpoints_csv(breakpoints_path, breakpoint_rows)
    write_version(version_path, INPUT_AUC_PATH, lenses_hash, fingerprint,
                  environment, derived, len(curve_rows), len(breakpoint_rows),
                  breakpoints_hash)

    print(f"\nWrote {curves_path}")
    print(f"Wrote {breakpoints_path}")
    print(f"Wrote {version_path}")
    print(f"Version: {breakpoints_hash}")

if __name__ == "__main__":
    main()
