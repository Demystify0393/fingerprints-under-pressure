"""
features.py - Apply the different degradation ladders on anchor images.

Reads the anchor manifest and for every anchor image, applies the differnt degradations (degradation bank).
The three feature families are measured and two familiy breakpoint methods are used:

    Spectral family (66 features) - Azimuthally averaged log1p-maagnitude DFT, rings 1-64,
                                    slope of that profile (natural-log domain), and HF energy fraction beyond half the radius
    Residual family (15 features) - R = I - Gaussian(sigma=1) per RGB channel, absmean, std,
                                    energy, p99, fraction > 3 sigma(|R|) per channel
    Colour family (13 features)   - Per-channel mean/std/skew and HSV saturation/value/mean/std

    Readouts (2 features)         - spectral_slope (log-power radial fit, bins 8-120) and residual_autocorr (median-3 residual)

Degradation ladder stages are computed, but not stored on disk. Each stage is applied to anchor JPEG images.

Outputs (default outputs/features/):
    features_manifest.csv - one row per (image, condition)
    features_version.txt  - provenance, features_hash, and environment
"""

import csv
import hashlib
import io
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import PIL
import skimage
from PIL import Image, ImageFilter
from skimage.color import rgb2gray, rgb2hsv
from skimage.filters import gaussian

import config as cfg

# Constants
INPUT_ANCHOR_PATH         = Path("outputs/anchor_images/anchor_manifest.csv")
INPUT_ANCHOR_VERSION_PATH = Path("outputs/anchor_images/anchor_version.txt")
# Anchor JPEGs stored here
INPUT_ANCHOR_ROOT         = Path("outputs/anchor_images")
ANCHOR_HASH_LINE_PREFIX   = "anchor_hash="
OUTPUT_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("outputs/features")

PROGRESS_EVERY = 2000
SLOPE_R_MIN, SLOPE_R_MAX = 8, 120
RESIDUAL_SHIFTS = ((0, 2), (2, 0), (2, 2), (0, 4))
FLOAT_FORMAT = "{:.6f}"

def build_feature_columns() -> list[str]:
    """
    The 96 measured columns - three fingerprint families (spectral, residual, colour) and two breakpoint readings.
    """
    columns = [f"spec_ring_{ring:03d}" for ring in range(1, 65)]
    columns += ["spec_slope", "spec_hf_ratio"]
    for channel_name in ("r", "g", "b"):
        columns += [f"resid_{stat}_{channel_name}" for stat in
                    ("absmean", "std", "energy", "p99", "frac3sig")]
    for channel_name in ("r", "g", "b"):
        columns += [f"colour_{channel_name}_{stat}" for stat in ("mean", "std", "skew")]
    columns += ["colour_sat_mean", "colour_sat_std", "colour_val_mean", "colour_val_std"]
    columns += ["spectral_slope", "residual_autocorr"]
    assert len(columns) == 66 + 15 + 13 + 2, "Not the correct number of features"
    return columns

FEATURE_COLUMNS = ["dataset", "group", "class", "rel_path", "split", "coverage",
                   "condition"] + build_feature_columns()

# Helper functions
def read_anchor_hash(version_file_path: Path) -> str:
    """
    Extract the frozen anchor set's hash from anchor_version.txt.

    Force program exit if the file or the hash line is missing.
    """
    if not version_file_path.is_file():
        sys.exit(f"Anchor version not found: {version_file_path}")
    for line in version_file_path.read_text(encoding="utf-8").splitlines():
        if line.startswith(ANCHOR_HASH_LINE_PREFIX):
            return line.split("=", 1)[1].strip()
    sys.exit(f"No '{ANCHOR_HASH_LINE_PREFIX}' line in {version_file_path}")

def load_anchor_rows(manifest_path: Path) -> list[dict]:
    """
    Read anchor manifest.
    """
    if not manifest_path.is_file():
        sys.exit(f"Anchor manifest not found: {manifest_path} - stage 3 must be frozen first")
    with manifest_path.open(encoding="utf-8", newline="") as manifest_file:
        anchor_rows = list(csv.DictReader(manifest_file))
    if not anchor_rows:
        sys.exit("Anchor manifest is empty")
    return anchor_rows

def environment_line() -> str:
   """
   Grabs environment details.
   """
   return (f"python {sys.version.split()[0]} pillow {PIL.__version__} "
           f"numpy {np.__version__} scikit-image {skimage.__version__}")

def config_fingerprint() -> str:
    """
    SHA-256 hash over every pin in config.py.
    """
    pins = {name: value for name, value in vars(cfg).items() if name.isupper() and not name.startswith("_")}
    ground_truth_json = json.dumps(pins, sort_keys=True, default=str)
    return f"sha256: {hashlib.sha256(ground_truth_json.encode("utf-8")).hexdigest()}"

# Degradation Bank
def condition_bank() -> list[tuple[str, str, dict]]:
    """
    The 13 degradation conditions from config.py in order - Anchor first, then three ladders.
    """
    bank = [("anchor", "anchor", {})]
    bank += [(f"jpeg_q{quality}", "jpeg", {"quality": quality})
             for quality in cfg.LADDER_JPEG_QF]
    bank += [(f"blur_s{sigma}", "blur", {"sigma": sigma})
             for sigma in cfg.LADDER_BLUR_SIGMA]
    bank += [(f"resize_f{factor}", "resize", {"factor": factor})
             for factor in cfg.LADDER_RESIZE_S]
    assert len(bank) == cfg.N_CONDITIONS, "Bank size != N_CONDITIONS from config"
    return bank

def apply_degradation(base_rgb: Image.Image, family:str, params: dict) -> Image.Image:
    """
    One degradation applied to the anchor image.

    Anchor and degradation conditions:
        anchor -> (clean reference image at JPEG QF95)
        jpeg   -> re-encode image at quality, then decode
        blur   -> GaussianBlur (PIL raidus is the signma in config)
        resize -> bicubic down to round(256 * factor), then bicubic back up to 256
    """
    if family == "anchor":
        return base_rgb
    if family == "jpeg":
        rung_buffer = io.BytesIO()
        base_rgb.save(rung_buffer, format="JPEG", quality=params["quality"],
                      subsampling=cfg.ANCHOR_SUBSAMPLING)
        return Image.open(rung_buffer).convert("RGB")
    if family == "blur":
        return base_rgb.filter(ImageFilter.GaussianBlur(radius=params["sigma"]))
    if family == "resize":
        small_size = round(cfg.GEOMETRY_SIZE * params["factor"])
        down = base_rgb.resize((small_size, small_size), Image.Resampling.BICUBIC)
        return down.resize((cfg.GEOMETRY_SIZE, cfg.GEOMETRY_SIZE), Image.Resampling.BICUBIC)
    sys.exit(f"Unknown degradation family: {family}")

# Three family features
def spectrum_features(pixels: np.ndarray) -> dict[str, float]:
    """
    Spectrum family.

    Azimuthally averaged log1p-magnitude DFT (rings 1-64), slope of that profile (natural log domain, rings 1-64)
    and the HF energy fraction beyond half the raidus (upsampling and JPEG races live there).
    """
    grayscale = rgb2gray(pixels)
    frequency_shift = np.fft.fftshift(np.fft.fft2(grayscale))
    magnitude = np.abs(frequency_shift)
    log_magnitude = np.log1p(magnitude)

    height, width = log_magnitude.shape
    center_y, center_x = height // 2, width // 2
    grid_y, grid_x = np.ogrid[:height, :width]
    radius_float = np.sqrt((grid_y - center_y) ** 2 + (grid_x - center_x) ** 2)
    radius_int = radius_float.astype(int)
    ring_sums = np.bincount(radius_int.ravel(), weights=log_magnitude.ravel())
    ring_counts = np.bincount(radius_int.ravel())
    profile = ring_sums / np.maximum(ring_counts, 1)   # skip DC bin (radius 0)

    features = {f"spec_ring_{ring:03d}": profile[ring] for ring in range(1, 65)}
    ring_indices = np.arange(1, 65)
    features["spec_slope"] = np.polyfit(np.log(ring_indices),
                                        np.log(profile[1:65] + 1e-9), 1)[0]
    power = magnitude ** 2
    total_power = power[radius_int > 0].sum()
    features["spec_hf_ratio"] = (power[radius_float > min(center_y, center_x) / 2.0].sum()
                                 / (total_power + 1e-12))
    return features

def residual_features(pixels: np.ndarray) -> dict[str, float]:
    """
    Residual family.

    R = I - Gaussian(sigma=1) per RGB channel. Five magnitude stats per channel.
    """
    features: dict[str, float] = {}
    for channel_index, channel_name in enumerate(("r", "g", "b")):
        channel = pixels[:, :, channel_index]
        blur = gaussian(channel, sigma=1.0)
        residual = channel - blur
        residual_mag = np.abs(residual)
        features[f"resid_absmean_{channel_name}"] = residual_mag.mean()
        features[f"resid_std_{channel_name}"] = residual.std()
        features[f"resid_energy_{channel_name}"] = (residual * residual).mean()
        features[f"resid_p99_{channel_name}"] = np.percentile(residual_mag, 99)
        features[f"resid_frac3sig_{channel_name}"] = \
            (residual_mag > 3 * (residual_mag.std() + 1e-12)).mean()
    return features

def colour_features(pixels: np.ndarray) -> dict[str, float]:
    """
    Colour family.

    Per-channel mean/std/skew and HSV saturation/value mean/std.
    """
    features: dict[str, float] = {}
    for channel_index, channel_name in enumerate(("r", "g", "b")):
        channel = pixels[:, :, channel_index]
        channel_mean = channel.mean()
        channel_std = channel.std() + 1e-12
        features[f"colour_{channel_name}_mean"] = channel_mean
        features[f"colour_{channel_name}_std"] = channel_std
        features[f"colour_{channel_name}_skew"] = \
            (((channel - channel_mean) / channel_std) ** 3).mean()
    hsv = rgb2hsv(pixels)
    features["colour_sat_mean"] = hsv[:, :, 1].mean()
    features["colour_sat_std"] = hsv[:, :, 1].std()
    features["colour_val_mean"] = hsv[:, :, 2].mean()
    features["colour_val_std"] = hsv[:, :, 2].std()
    return features

# Breakpoint measurements
def spectral_slope(gray: np.ndarray) -> float:
    """
    Radially averaged FFT power spectrum slope.

    2D FFT of 256x256 grayscale pixels -> power -> mean power per unit -> radial bin ->
    ordinary least squares of log10(power) vs log10(radius) over mid-high band (SLOPE_R_MIN, SLOPE_R_MAX).
    Lowest bins carry edge effects
    """
    size = gray.shape[0]
    grid = np.mgrid[0:size, 0:size]
    radius = np.sqrt((grid[1] - size // 2) ** 2 + (grid[0] - size // 2) ** 2).astype(int)
    power = np.abs(np.fft.fftshift(np.fft.fft2(gray))) ** 2
    bin_sums = np.bincount(radius.ravel(), weights=power.ravel())
    bin_counts = np.bincount(radius.ravel())
    mean_power = bin_sums / bin_counts
    fit_bins = np.arange(SLOPE_R_MIN, SLOPE_R_MAX + 1)
    fit_power = mean_power[fit_bins]
    if not np.all(fit_power > 0.0):
        return 0.0
    slope, _ = np.polyfit(np.log10(fit_bins), np.log10(fit_power), 1)
    return float(slope)

def residual_autocorr(gray: np.ndarray, img: Image.Image) -> float:
    """
    PRNU-style residual statistic.

    Residual = pixels - 3x3 median (high-pass); statistic = mean |Pearson|
    correlation of the residual with itself at fixed shifts >= 2 px.
    """
    median_image = img.filter(ImageFilter.MedianFilter(3))
    residual = gray - np.asarray(median_image, dtype=np.float64)
    correlations = []
    for dy, dx in RESIDUAL_SHIFTS:
        window_a = residual[: gray.shape[0] - dy, : gray.shape[1] - dx]
        window_b = residual[dy:, dx:]
        window_a -= window_a.mean()
        window_b -= window_b.mean()
        denominator = window_a.std() * window_b.std()
        correlations.append(0.0 if denominator == 0
                            else abs(float((window_a * window_b).mean() / denominator)))
    return float(sum(correlations) / len(correlations))

def measure_row(condition_rgb: Image.Image) -> dict[str, float]:
    """
    All 96 feature values for one degradation condition.

    One array conversion per condition. Note that the breakpoint measurements use the Pillow-L grayscale for input.
    """
    pixels = np.asarray(condition_rgb, dtype=np.float64) / 255.0
    img = condition_rgb.convert("L")
    gray = np.asarray(img, dtype=np.float64)
    measured = {}
    measured.update(spectrum_features(pixels))
    measured.update(residual_features(pixels))
    measured.update(colour_features(pixels))
    measured["spectral_slope"] = spectral_slope(gray)
    measured["residual_autocorr"] = residual_autocorr(gray, img)
    assert set(measured) == set(build_feature_columns()), "Measured keys != columns"
    return measured

# Identity
def text_for_hashing(input_anchor_path: Path, anchor_hash: str, fingerprint: str,
                     environment: str, sorted_feature_rows: list[dict]) -> str:
    """
    The features manifest's identity: provenance lines, every row (tab-joined, sorted).
    anchor set, config, and environment give the identical features_hash.
    """
    lines = [
        "# Features Manifest",
        f"input_anchor={input_anchor_path.as_posix()}",
        f"input_anchor_hash={anchor_hash}",
        f"features_config_fingerprint={fingerprint}",
        f"env={environment}",
    ] + ["\t".join(str(row[column]) for column in FEATURE_COLUMNS)
         for row in sorted_feature_rows]
    return "\n".join(lines) + "\n"

def assert_integrity(anchor_rows: list[dict], feature_rows: list[dict], bank: list) -> None:
    """
    Three checks before anything is hashed:
      1. Row count = 1 per anchor_only, 13 per full_bank
      2. Every full_bank image has the complete bank, every anchor_only image
         exactly the anchor condition
      3. No duplicate (image, condition) pair.
    """
    expected_rows = sum(len(bank) if row["coverage"] == "full_bank" else 1
                        for row in anchor_rows)
    assert len(feature_rows) == expected_rows, "Row count != coverage"
    seen_pairs: set[tuple[str, str, str]] = set()
    for row in feature_rows:
        pair = (row["dataset"], row["rel_path"], row["condition"])
        assert pair not in seen_pairs, f"Duplicate condition row: {pair}"
        seen_pairs.add(pair)
    conditions_per_image: dict[tuple[str, str], int] = {}
    for row in feature_rows:
        key = (row["dataset"], row["rel_path"])
        conditions_per_image[key] = conditions_per_image.get(key, 0) + 1
    for anchor_row in anchor_rows:
        key = (anchor_row["dataset"], anchor_row["rel_path"])
        expected = len(bank) if anchor_row["coverage"] == "full_bank" else 1
        assert conditions_per_image.get(key) == expected, f"Incomplete bank for {key}"

# Output
def write_features_manifest(manifest_path: Path, sorted_feature_rows: list[dict]) -> None:
    """
    The features manifest - one row per (image, condition).
    """
    with manifest_path.open("w", newline="", encoding="utf-8") as manifest_file:
        writer = csv.writer(manifest_file, lineterminator="\n")
        writer.writerow(FEATURE_COLUMNS)
        for row in sorted_feature_rows:
            writer.writerow([row[column] for column in FEATURE_COLUMNS])

def write_features_version(version_path: Path, input_anchor_path: Path, anchor_hash: str,
                           fingerprint: str, environment: str, num_rows: int,
                           num_bank_rows: int, num_anchor_rows: int, features_hash: str) -> None:
    """
    Provenance record.
    """
    lines = [
        "# Features Manifest",
        f"generated_utc={datetime.now(UTC).isoformat()}",
        f"input_anchor={input_anchor_path.as_posix()}",
        f"input_anchor_hash={anchor_hash}",
        f"features_config_fingerprint={fingerprint}",
        f"env={environment}",
        f"features_hash=sha256:{features_hash}",
        f"version={features_hash}",
        f"rows={num_rows} bank_rows={num_bank_rows} anchor_rows={num_anchor_rows}",
    ]
    version_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

# Driver
def main() -> None:
    """
    Driver.

    Load anchor manifest -> apply the degradation bank -> measure all three
    families breakpoint readings -> verify integrity -> freeze under hash.
    """
    manifest_path = OUTPUT_DIR / "features_manifest.csv"
    version_path = OUTPUT_DIR / "features_version.txt"
    if manifest_path.exists():
        sys.exit("features_manifest.csv exists. Exiting program...")

    bank = condition_bank()
    print(f"Bank ({len(bank)}): " + ", ".join(condition_id for condition_id, _, _ in bank))
    environment = environment_line()
    print(f"Env: {environment}")

    anchor_hash = read_anchor_hash(INPUT_ANCHOR_VERSION_PATH)
    anchor_rows = load_anchor_rows(INPUT_ANCHOR_PATH)
    num_full_bank = sum(1 for row in anchor_rows if row["coverage"] == "full_bank")
    num_anchor_only = len(anchor_rows) - num_full_bank
    print(f"Input anchor: {INPUT_ANCHOR_PATH} Anchors: {len(anchor_rows)}  "
          f"Hash: {anchor_hash}")
    print(f"Coverage: full_bank {num_full_bank} x {len(bank)} = "
          f"{num_full_bank * len(bank)} bank rows, anchor_only {num_anchor_only} x 1")

    feature_rows: list[dict] = []
    for anchor_index, anchor_row in enumerate(anchor_rows, start=1):
        anchor_bytes = (INPUT_ANCHOR_ROOT / anchor_row["anchor_path"]).read_bytes()
        base_rgb = Image.open(io.BytesIO(anchor_bytes)).convert("RGB")
        conditions = bank if anchor_row["coverage"] == "full_bank" else bank[:1]
        for condition_id, family, params in conditions:
            measured = measure_row(apply_degradation(base_rgb, family, params))
            feature_rows.append({
                "dataset": anchor_row["dataset"],
                "group": anchor_row["group"],
                "class": anchor_row["class"],
                "rel_path": anchor_row["rel_path"],
                "split": anchor_row["split"],
                "coverage": anchor_row["coverage"],
                "condition": condition_id,
                **{name: FLOAT_FORMAT.format(measured[name])
                   for name in build_feature_columns()},
            })
        if anchor_index % PROGRESS_EVERY == 0:
            print(f"[{anchor_index}/{len(anchor_rows)}] anchors measured")

    assert_integrity(anchor_rows, feature_rows, bank)

    bank_order = {condition_id: position for position, (condition_id, _, _) in enumerate(bank)}
    sorted_feature_rows = sorted(feature_rows, key=lambda row:
                                 (row["dataset"], row["group"], row["class"],
                                  row["rel_path"], bank_order[row["condition"]]))
    fingerprint = config_fingerprint()
    canonical_text = text_for_hashing(INPUT_ANCHOR_PATH, anchor_hash, fingerprint,
                                      environment, sorted_feature_rows)
    features_hash = hashlib.sha256(canonical_text.encode("utf-8")).hexdigest()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    write_features_manifest(manifest_path, sorted_feature_rows)
    write_features_version(version_path, INPUT_ANCHOR_PATH, anchor_hash, fingerprint,
                           environment, len(feature_rows),
                           num_full_bank * len(bank), num_anchor_only, features_hash)

    print(f"\nWrote {manifest_path}")
    print(f"Wrote {version_path}")
    print(f"Rows: {len(feature_rows)} (bank {num_full_bank * len(bank)} and anchor {num_anchor_only})")
    print(f"Version: {features_hash}")

if __name__ == "__main__":
    main()
