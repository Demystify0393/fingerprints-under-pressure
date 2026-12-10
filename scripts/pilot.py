"""
pilot.py -- Determine if classical fingerprint pipeline works
"""

import argparse
import io
import random
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.color import rgb2gray, rgb2hsv
from skimage.filters import gaussian
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

# Will only be JPEG or PNG, but you never know
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
# 256x256
SIZE = 256
RESAMPLE = Image.Resampling.BILINEAR

def list_images(directory):
    """
    Return the images in the specified image directory
    """
    directory = Path(directory)
    files = [p for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in IMG_EXTS]
    files.sort()
    return files

def load_image(path, degrade_q=None, mode="resize"):
    """
    Load image -> convert image to RGB -> resize or crop -> optional JPEG re-encode
    """
    # Opens image and converts it to 3 channel RGB
    img = Image.open(path).convert("RGB")
    if mode == "crop":
        w, h = img.size
        # Need at least 256x256 to crop or else resize
        if min(w, h) >= SIZE:
            # Center crop
            left = (w - SIZE) // 2
            top = (h - SIZE) // 2
            img = img.crop((left, top, left + SIZE, top + SIZE))
        # Too small to crop
        else:
            img = img.resize((SIZE, SIZE), RESAMPLE)
    else:
        img = img.resize((SIZE, SIZE), RESAMPLE)
    # If degradation is chosen
    if degrade_q is not None:
        # A file-like object needed to write into
        buffer = io.BytesIO()
        # Degradation happens here
        img.save(buffer, format="JPEG", quality=int(degrade_q))
        # Rewind buffer
        buffer.seek(0)
        # Convert buffer back to pixel image
        img = Image.open(buffer).convert("RGB")
    # Values in array between 0 and 1
    return np.asarray(img, dtype=np.float64) / 255.0

def spectrum_feat(img):
    """
    Azimuthally averaged log-magnitude DFT (rings 1 - 64), plus two summaries:
    - Slope: 1/f decay rate of the spectrum
    - HF: fraction of total spectral energy above half the radius (upsampling / JPEG traces there)
    Returns a 66-dimension vector
    """
    # Convert to luminance (what grayscale represents)
    grayscale = rgb2gray(img)
    # FFT, then shift DC to center
    frequency_shift = np.fft.fftshift(np.fft.fft2(grayscale))
    # Take magnitudes (amount of energy)
    mag = np.abs(frequency_shift)
    # Compress high frequency components into a range
    log_mag = np.log1p(mag)

    h, w = log_mag.shape
    # For each of the 65,536 spectrum pixels, compute its distance from the DC center
    # and assign it to a concentric ring
    cy, cx = h // 2, w // 2
    y, x = np.ogrid[:h, :w]
    # Float radii for HF mask
    rf = np.sqrt((y - cy) ** 2 + (x - cx) ** 2)
    # Integer rings for averages
    ri = rf.astype(int)
    sums = np.bincount(ri.ravel(), weights=log_mag.ravel())
    counts = np.bincount(ri.ravel())
    profile = sums / np.maximum(counts, 1)
    # Skip DC bin (radius 0)
    feats = list(profile[1:65])

    rr = np.arange(1, 65)
    # Least square fit and returns coefficients highest order first
    slope = np.polyfit(np.log(rr), np.log(profile[1:65] + 1e-9), 1)[0]
    power = mag ** 2
    total = power[ri > 0].sum()
    hf_ratio = power[rf > min(cy, cx) / 2.0].sum() / (total + 1e-12)
    feats += [slope, hf_ratio]
    return np.array(feats, dtype=np.float64)

def residual_feat(img):
    """
    Noise residual R = I - Gaussian_blur(I), summarised per RGB channel.
    Low frequency channel cancels out, leaving high-pass residual (fine detail).
    """
    feats = []
    # 3 RGB channels
    for c in range(3):
        # All rows, all cols, channel c (256, 256, 3)
        ch = img[:, :, c]
        blur = gaussian(ch, sigma=1.0)
        result = ch - blur
        fluctuation_mag = np.abs(result)
        feats += [
            # Mean mag
            fluctuation_mag.mean(),
            result.std(),
            # Energy
            (result * result).mean(),
            np.percentile(fluctuation_mag, 99),
            # Fraction of pixels over 3 sigma
            (fluctuation_mag > 3 * (fluctuation_mag.std() + 1e-12)).mean(),
        ]
    return np.array(feats, dtype=np.float64)

def colour_feat(img):
    """
    Colour stats: per-channel mean/std/skew + HSV saturation/value.
    """
    feats = []
    for c in range(3):
        ch = img[:, :, c]
        mean = ch.mean()
        std = ch.std() + 1e-12
        # Mean, std, skew
        feats += [mean, std, (((ch - mean) / std) ** 3).mean()]

    hsv = rgb2hsv(img)
    # Saturation
    feats += [hsv[:, :, 1].mean(), hsv[:, :, 1].std()]
    # Value
    feats += [hsv[:, :, 2].mean(), hsv[:, :, 2].std()]
    return np.array(feats, dtype=np.float64)

def extract_features(files, degrade_q, mode, label):
    """
    Takes a list of file paths from one class (real or fake) and converts it into three features matrices -
    one per fingerprint family.
    """
    xs_spec, xs_res, xs_col = [], [], []
    kept, skipped = 0, 0
    # Use tqdm for progress bar
    for p in tqdm(files, desc=f"features [{label}]", unit="img"):
        # If image doesn't load, skip it - Don't let it get placed into arrays
        try:
            img = load_image(p, degrade_q, mode)
        except Exception:
            skipped += 1
            continue

        xs_spec.append(spectrum_feat(img))
        xs_res.append(residual_feat(img))
        xs_col.append(colour_feat(img))
        kept += 1

    print(f"Kept {kept} / skipped {skipped} corrupt")
    return (np.array(xs_spec), np.array(xs_res), np.array(xs_col), kept)

def main():
    ap = argparse.ArgumentParser(description="Classical fingerprint pilot")
    ap.add_argument("--real", required=True,
        help="folder with real images, ex. data/unbiased-tiny-genimage/Nature")
    ap.add_argument("--fake", required=True,
        help="folder with fake images, ex. data/unbiased-tiny-genimage/stable_diffusion_v_1_5")
    ap.add_argument("--n", type=int, default=500,
        help="images per class (default 500)")
    ap.add_argument("--degrade", type=int, default=None,
        help="JPEG quality 1-100 for identical re-encode of both classes, ex. 95. Omitted means no re-encode")
    ap.add_argument("--mode", choices=["resize", "crop"], default="resize",
        help="geometry: resize image to 256x256 (default) or center-crop a native 256x256 patch (protects spectral detail)")
    args = ap.parse_args()

    if args.degrade is not None and not (1 <= args.degrade <= 100):
        ap.error("--degrade must be between 1 and 100")

    real_files = list_images(args.real)
    fake_files = list_images(args.fake)

    print(f"Real directory: {args.real} ({len(real_files)} image files found)")
    print(f"Fake directory: {args.fake} ({len(fake_files)} image files found)")

    if not real_files or not fake_files:
        raise SystemExit("No image files found - check directory paths")

    n = min(args.n, len(real_files), len(fake_files))
    if n < args.n:
        print(f"Using n={n} per class (fewer images available than requested")

    # Fixed seed
    rng = random.Random(0)
    real_pick = rng.sample(real_files, n)
    fake_pick = rng.sample(fake_files, n)

    print("Extracting features...")
    Xr_spec, Xr_res, Xr_col, kr = extract_features(real_pick, args.degrade, args.mode, "real")
    Xf_spec, Xf_res, Xf_col, kf = extract_features(fake_pick, args.degrade, args.mode, "fake")

    families = {
        "spectrum": (Xr_spec, Xf_spec),
        "residual": (Xr_res, Xf_res),
        "colour": (Xr_col, Xf_col),
        "combined": (np.hstack([Xr_spec, Xr_res, Xr_col]),
            np.hstack([Xf_spec, Xf_res, Xf_col])),
    }
    print(f"Feature dimensions: spectrum={Xr_spec.shape[1]}, residual={Xr_res.shape[1]}, colour={Xr_col.shape[1]}, combined={families['combined'][0].shape[1]}")

    # Define classifiers
    log_reg = make_pipeline(StandardScaler(),
        LogisticRegression(max_iter=2000, C=1.0))
    rf = RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=-1)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

    mode_txt = (f"JPEG re-encode QF {str(args.degrade) if args.degrade is not None else 'None'}")
    print(f"Class: real={kr}, fake={kf}, geometry={args.mode}, degradation={mode_txt}")

    header = f"{'Features':<10} {'Classifier':<10} {'AUROC (5-fold CV)':>22}"
    print(header)
    print("-" * len(header))

    for name, (Xr, Xf) in families.items():
        X = np.vstack([Xr, Xf])
        y = np.array([0] * Xr.shape[0] + [1] * Xf.shape[0])
        for cname, clf in (("log_reg", log_reg), ("rf", rf)):
            # This step also does the training of the classifiers
            scores = cross_val_score(clf, X, y, cv=cv, scoring="roc_auc")
            print(f"{name:<10} {cname:<10} {scores.mean():>13.3f} +- {scores.std():.3f}")

if __name__ == "__main__":
    main()
