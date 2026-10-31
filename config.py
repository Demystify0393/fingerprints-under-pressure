"""
config.py - All pinned constants live here.
"""

GEOMETRY_SIZE      = 256
ANCHOR_QUALITY     = 95
ANCHOR_SUBSAMPLING = "4:4:4"

SPLIT_SEED         = 0
SPLIT_STRATIFY_BY  = "generator"
CALIBRATION_FRAC   = 0.10

DEDUPE_HASH        = "phash64"
DEDUPE_HAMMING_MAX = 4

MIN_NATIVE_DIM     = 256

LADDER_JPEG_QF     = [85, 70, 50, 30]
LADDER_BLUR_SIGMA  = [1.0, 2.0, 3.0, 4.0]
LADDER_RESIZE_S    = [0.75, 0.60, 0.50, 0.45]
N_CONDITIONS       = 1 + len(LADDER_JPEG_QF) + len(LADDER_BLUR_SIGMA) + len(LADDER_RESIZE_S)  # 13

GENIMAGE_ROOT = "data/unbiased-tiny-genimage"
SCORED_FAKE_FOLDERS = ["ADM", "glide", "Midjourney", "stable_diffusion_v_1_5", "VQDM", "wukong"]
REAL_FOLDER         = "Nature"
# Cold-start = trained only on GAN-era images, no diffusion
COLDSTART_ROOT       = "data/cnndetection-train"
COLDSTART_CATEGORIES = ["airplane", "bicycle", "bird"]
COLDSTART_CLASSES    = ["0_real", "1_fake"]
# Training population - never scored, no bank
COLDSTART_COVERAGE = "anchor_only"
# Per (category, class) cell; 0 = no cap
COLDSTART_CELL_CAP = 2000

BREAKPOINT_DELTA    = 0.10
BREAKPOINT_SENS     = [0.05, 0.15]
BOOTSTRAP_N         = 2000
