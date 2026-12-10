"""
config.py - All pinned constants live here.
"""

GEOMETRY_SIZE      = 256
# Anchor compression always applied, never original
ANCHOR_QUALITY     = 95
ANCHOR_SUBSAMPLING = "4:4:4"

SPLIT_SEED         = 0
SPLIT_STRATIFY_BY  = "generator"
TRAIN_FRAC         = 0.70
CALIBRATION_FRAC   = 0.10
TEST_FRAC          = 0.20

DEDUPE_HASH        = "phash64"
DEDUPE_HAMMING_MAX = 4
MIN_NATIVE_DIM     = 256

LADDER_JPEG_QF     = [85, 70, 50, 30]
LADDER_BLUR_SIGMA  = [1.0, 2.0, 3.0, 4.0]
LADDER_RESIZE_S    = [0.85, 0.70, 0.50, 0.30]
N_CONDITIONS       = 1 + len(LADDER_JPEG_QF) + len(LADDER_BLUR_SIGMA) + len(LADDER_RESIZE_S) # 13

GENIMAGE_ROOT = "data/unbiased-tiny-genimage"
SCORED_FAKE_FOLDERS = ["ADM", "glide", "Midjourney", "stable_diffusion_v_1_5", "VQDM", "wukong"]
REAL_FOLDER         = "Nature"
# Cold-start = trained only on GAN-era images, no diffusion
COLDSTART_ROOT       = "data/cnndetection-train"
COLDSTART_CATEGORIES = ["airplane", "bicycle", "bird"]
COLDSTART_CLASSES    = ["0_real", "1_fake"]
# Training population - never scored, no bank
# Cold-start should never touch GenImage data
COLDSTART_COVERAGE = "anchor_only"
# Per (category, class) cell; 0 = no cap
# Max records per (category, class) cell
COLDSTART_CELL_CAP = 2000
COLDSTART_TRAIN_FRAC = 0.90
COLDSTART_CAL_FRAC   = 0.10

# AUC drop vs. previous ladder stage
BREAKPOINT_DELTA    = 0.10
# Sensitivity deltas
BREAKPOINT_SENS     = [0.05, 0.15]
BOOTSTRAP_N         = 2000
# For reproducibility
BOOTSTRAP_SEED       = 0
