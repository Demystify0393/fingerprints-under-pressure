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
